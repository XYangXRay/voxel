# Running on a remote machine (SSH)

To run the app on a remote machine (e.g. `eru`) and view it in a browser on your own
computer, start it as usual on the remote machine (`pixi run start` or `pixi run tomo`).
Over SSH the app:

```mermaid
flowchart LR
    subgraph local["💻 Your computer"]
        B["🌐 Browser<br/>http://localhost:8765"]
        T["🔐 ssh -N -L 8765:localhost:8765"]
    end
    subgraph remote["🖥️ Remote machine (eru)"]
        V["Voxel server<br/>localhost:8765"]
    end
    B --> T -->|"SSH tunnel"| V
```

- stays bound to `localhost` on the remote machine (not exposed on the network, since
  the assistant can run code)
- uses port **8765** (or a random free port if another user has it; `--port` overrides)
- does not try to open a browser on the remote machine
- prints the tunnel command for your computer:

```text
Voxel is running on the remote machine eru.nsls2.bnl.gov (port 8765).
To open it in a browser on your local computer, run there:

    ssh -N -L 8765:localhost:8765 <user>@eru.nsls2.bnl.gov

then browse to http://localhost:8765/
```

**Plain SSH terminal:** on your local computer, run the printed `ssh -N -L ...` command
(keep it open), then open `http://localhost:8765/`. If 8765 is already in use locally,
pick another local port, e.g. `ssh -N -L 9000:localhost:8765 ...` and open
`http://localhost:9000/`.

**VS Code Remote-SSH:** the integrated terminal sets `$BROWSER`, so the app asks VS Code
to open it in your local browser and forward the port. If nothing opens (e.g. with
`"remote.autoForwardPorts": false`), open the **Ports** panel, click **Forward a Port**,
enter the printed port, and open the forwarded address.

To stop it, press `Ctrl+C` in the remote terminal; close the tunnel with `Ctrl+C` locally.


---

[← Documentation index](README.md) · [Project README](../README.md)
