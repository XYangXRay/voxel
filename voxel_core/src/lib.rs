//! Native reciprocal-space conversion and 3D gridding for Voxel.
//!
//! Re-implements the subset of xrayutilities used by the RSM builder:
//! `QConversion.area` (area detector, no tilt / detrot) and
//! `Gridder3D` / `FuzzyGridder3D`, following the same conventions.

use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

type Vec3 = [f64; 3];
type Mat3 = [[f64; 3]; 3];

const IDENT: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn matmul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

fn matvec(m: &Mat3, v: &Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// m^T v (inverse of a rotation matrix).
fn mat_t_vec(m: &Mat3, v: &Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn norm(v: &Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Parse an xrayutilities axis/direction token such as "x+" or "z-".
fn parse_dir(spec: &str) -> PyResult<(usize, f64)> {
    let b = spec.as_bytes();
    let bad = || PyValueError::new_err(format!("invalid axis '{spec}' (expected [xyz][+-])"));
    if b.len() != 2 {
        return Err(bad());
    }
    let idx = match b[0] {
        b'x' => 0,
        b'y' => 1,
        b'z' => 2,
        _ => return Err(bad()),
    };
    let sign = match b[1] {
        b'+' => 1.0,
        b'-' => -1.0,
        _ => return Err(bad()),
    };
    Ok((idx, sign))
}

fn dir_vec(spec: &str, scale: f64) -> PyResult<Vec3> {
    let (i, s) = parse_dir(spec)?;
    let mut v = [0.0; 3];
    v[i] = s * scale;
    Ok(v)
}

/// Right-handed rotation about +axis (left-handed for "-").
fn rotation(spec: &str, angle: f64) -> PyResult<Mat3> {
    let (axis, sign) = parse_dir(spec)?;
    let (s, c) = (sign * angle).sin_cos();
    Ok(match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    })
}

/// Compose circle rotations outer -> inner: R = R_0 · R_1 · ... · R_n.
fn chain(axes: &[String], angles: &[f64], deg: bool) -> PyResult<Mat3> {
    if axes.len() != angles.len() {
        return Err(PyValueError::new_err(format!(
            "{} axes but {} angles given",
            axes.len(),
            angles.len()
        )));
    }
    let mut m = IDENT;
    for (ax, &a) in axes.iter().zip(angles) {
        let a = if deg { a.to_radians() } else { a };
        m = matmul(&m, &rotation(ax, a)?);
    }
    Ok(m)
}

/// Momentum transfer (sample frame, 1/Å incl. 2π) of every pixel of an area
/// detector for one goniometer position. Returns an (nch1, nch2, 3) array.
#[pyfunction]
#[pyo3(signature = (
    sample_axes, detector_axes, sample_angles, detector_angles, r_i,
    dir1, dir2, cch1, cch2, nch1, nch2, distance, pwidth1, pwidth2,
    wavelength, deg = true
))]
#[allow(clippy::too_many_arguments)]
fn area_q<'py>(
    py: Python<'py>,
    sample_axes: Vec<String>,
    detector_axes: Vec<String>,
    sample_angles: Vec<f64>,
    detector_angles: Vec<f64>,
    r_i: [f64; 3],
    dir1: &str,
    dir2: &str,
    cch1: f64,
    cch2: f64,
    nch1: usize,
    nch2: usize,
    distance: f64,
    pwidth1: f64,
    pwidth2: f64,
    wavelength: f64,
    deg: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    if !(wavelength > 0.0 && distance > 0.0) {
        return Err(PyValueError::new_err("wavelength and distance must be positive"));
    }
    let m = chain(&sample_axes, &sample_angles, deg)?;
    let d = chain(&detector_axes, &detector_angles, deg)?;
    let rn = norm(&r_i);
    if rn == 0.0 {
        return Err(PyValueError::new_err("r_i must be non-zero"));
    }
    let ri_u = [r_i[0] / rn, r_i[1] / rn, r_i[2] / rn];
    let k0 = 2.0 * std::f64::consts::PI / wavelength;
    let ki = [ri_u[0] * k0, ri_u[1] * k0, ri_u[2] * k0];
    let d1 = dir_vec(dir1, pwidth1)?;
    let d2 = dir_vec(dir2, pwidth2)?;

    let mut out = vec![0.0f64; nch1 * nch2 * 3];
    if nch2 > 0 {
        py.allow_threads(|| {
            out.par_chunks_mut(nch2 * 3).enumerate().for_each(|(i, row)| {
                let di = i as f64 - cch1;
                for j in 0..nch2 {
                    let dj = j as f64 - cch2;
                    let mut r = [0.0; 3];
                    for k in 0..3 {
                        r[k] = ri_u[k] * distance + di * d1[k] + dj * d2[k];
                    }
                    let rr = matvec(&d, &r);
                    let n = norm(&rr);
                    let q = [
                        rr[0] / n * k0 - ki[0],
                        rr[1] / n * k0 - ki[1],
                        rr[2] / n * k0 - ki[2],
                    ];
                    row[3 * j..3 * j + 3].copy_from_slice(&mat_t_vec(&m, &q));
                }
            });
        });
    }
    let arr = Array3::from_shape_vec((nch1, nch2, 3), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Regular 3D grid accumulator. Bin centers run from min to max inclusive
/// (xrayutilities convention: step = (max - min) / (n - 1)).
#[pyclass(module = "voxel_core")]
struct Grid3 {
    n: [usize; 3],
    lo: Vec3,
    hi: Vec3,
    data: Vec<f64>,
    norm: Vec<f64>,
}

impl Grid3 {
    fn step(&self, a: usize) -> f64 {
        if self.n[a] > 1 {
            (self.hi[a] - self.lo[a]) / (self.n[a] - 1) as f64
        } else {
            f64::INFINITY
        }
    }

    fn in_range(&self, a: usize, v: f64) -> bool {
        v >= self.lo[a] && v <= self.hi[a]
    }

    fn index(&self, a: usize, v: f64) -> usize {
        if self.n[a] == 1 {
            return 0;
        }
        let i = ((v - self.lo[a]) / self.step(a)).round_ties_even();
        (i.max(0.0) as usize).min(self.n[a] - 1)
    }

    /// Inclusive bin range touched by a box of `width` centred at `v`.
    fn span(&self, a: usize, v: f64, width: f64) -> (usize, usize) {
        if self.n[a] == 1 || width <= 0.0 {
            let i = self.index(a, v);
            return (i, i);
        }
        let d = self.step(a);
        let last = (self.n[a] - 1) as f64;
        let k0 = ((v - 0.5 * width - self.lo[a]) / d + 0.5).floor().clamp(0.0, last);
        let k1 = ((v + 0.5 * width - self.lo[a]) / d + 0.5).floor().clamp(0.0, last);
        (k0 as usize, k1 as usize)
    }

    /// Fraction of a box of `width` centred at `v` assigned to bin `k` of the
    /// clamped span [k0, k1]. As in xrayutilities, the part of the box outside
    /// the grid is credited to the edge bins.
    fn frac(&self, a: usize, k: usize, span: (usize, usize), v: f64, width: f64) -> f64 {
        let (k0, k1) = span;
        if self.n[a] == 1 || width <= 0.0 || k0 == k1 {
            return 1.0;
        }
        let d = self.step(a);
        if k == k0 {
            (self.lo[a] + (k as f64 + 0.5) * d - (v - 0.5 * width)) / width
        } else if k == k1 {
            (v + 0.5 * width - (self.lo[a] + (k as f64 - 0.5) * d)) / width
        } else {
            d / width
        }
    }

    #[inline]
    fn offset(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.n[1] + j) * self.n[2] + k
    }
}

fn slices<'a>(
    x: &'a PyReadonlyArrayDyn<'a, f64>,
    y: &'a PyReadonlyArrayDyn<'a, f64>,
    z: &'a PyReadonlyArrayDyn<'a, f64>,
    w: &'a PyReadonlyArrayDyn<'a, f64>,
) -> PyResult<(&'a [f64], &'a [f64], &'a [f64], &'a [f64])> {
    let (xs, ys, zs, ws) = (x.as_slice()?, y.as_slice()?, z.as_slice()?, w.as_slice()?);
    if xs.len() != ys.len() || ys.len() != zs.len() || zs.len() != ws.len() {
        return Err(PyValueError::new_err("x, y, z and data must have the same size"));
    }
    Ok((xs, ys, zs, ws))
}

#[pymethods]
impl Grid3 {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
        zmin: f64,
        zmax: f64,
    ) -> PyResult<Self> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(PyValueError::new_err("grid dimensions must be >= 1"));
        }
        let size = nx
            .checked_mul(ny)
            .and_then(|s| s.checked_mul(nz))
            .ok_or_else(|| PyValueError::new_err("grid too large"))?;
        Ok(Self {
            n: [nx, ny, nz],
            lo: [xmin, ymin, zmin],
            hi: [xmax, ymax, zmax],
            data: vec![0.0; size],
            norm: vec![0.0; size],
        })
    }

    fn clear(&mut self) {
        self.data.fill(0.0);
        self.norm.fill(0.0);
    }

    /// Nearest-bin accumulation (xrayutilities Gridder3D).
    fn add(
        &mut self,
        py: Python<'_>,
        x: PyReadonlyArrayDyn<'_, f64>,
        y: PyReadonlyArrayDyn<'_, f64>,
        z: PyReadonlyArrayDyn<'_, f64>,
        w: PyReadonlyArrayDyn<'_, f64>,
    ) -> PyResult<()> {
        let (xs, ys, zs, ws) = slices(&x, &y, &z, &w)?;
        let g = &mut *self;
        py.allow_threads(|| {
            for p in 0..xs.len() {
                let (vx, vy, vz, val) = (xs[p], ys[p], zs[p], ws[p]);
                if !val.is_finite()
                    || !g.in_range(0, vx)
                    || !g.in_range(1, vy)
                    || !g.in_range(2, vz)
                {
                    continue;
                }
                let o = g.offset(g.index(0, vx), g.index(1, vy), g.index(2, vz));
                g.data[o] += val;
                g.norm[o] += 1.0;
            }
        });
        Ok(())
    }

    /// Box-spread accumulation (xrayutilities FuzzyGridder3D).
    #[allow(clippy::too_many_arguments)]
    fn add_fuzzy(
        &mut self,
        py: Python<'_>,
        x: PyReadonlyArrayDyn<'_, f64>,
        y: PyReadonlyArrayDyn<'_, f64>,
        z: PyReadonlyArrayDyn<'_, f64>,
        w: PyReadonlyArrayDyn<'_, f64>,
        wx: f64,
        wy: f64,
        wz: f64,
    ) -> PyResult<()> {
        let (xs, ys, zs, ws) = slices(&x, &y, &z, &w)?;
        let g = &mut *self;
        py.allow_threads(|| {
            for p in 0..xs.len() {
                let (vx, vy, vz, val) = (xs[p], ys[p], zs[p], ws[p]);
                if !val.is_finite()
                    || !g.in_range(0, vx)
                    || !g.in_range(1, vy)
                    || !g.in_range(2, vz)
                {
                    continue;
                }
                let sx = g.span(0, vx, wx);
                let sy = g.span(1, vy, wy);
                let sz = g.span(2, vz, wz);
                for i in sx.0..=sx.1 {
                    let fx = g.frac(0, i, sx, vx, wx);
                    if fx == 0.0 {
                        continue;
                    }
                    for j in sy.0..=sy.1 {
                        let fxy = fx * g.frac(1, j, sy, vy, wy);
                        if fxy == 0.0 {
                            continue;
                        }
                        for k in sz.0..=sz.1 {
                            let f = fxy * g.frac(2, k, sz, vz, wz);
                            if f == 0.0 {
                                continue;
                            }
                            let o = g.offset(i, j, k);
                            g.data[o] += val * f;
                            g.norm[o] += f;
                        }
                    }
                }
            }
        });
        Ok(())
    }

    /// Gridded volume (nx, ny, nz); divides by the hit count when `normalize`.
    #[pyo3(signature = (normalize = true))]
    fn data<'py>(&self, py: Python<'py>, normalize: bool) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let vals: Vec<f64> = if normalize {
            self.data
                .iter()
                .zip(&self.norm)
                .map(|(&d, &n)| if n != 0.0 { d / n } else { d })
                .collect()
        } else {
            self.data.clone()
        };
        let arr = Array3::from_shape_vec((self.n[0], self.n[1], self.n[2]), vals)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }
}

#[pymodule]
fn voxel_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(area_q, m)?)?;
    m.add_class::<Grid3>()?;
    Ok(())
}
