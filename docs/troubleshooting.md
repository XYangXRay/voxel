# Troubleshooting

- **Won't start**: `pixi install`, then
  `pixi run python -c "from voxel.app.server import create_server; print('OK')"`.
- **"voxel_core not built" warning**: run `pixi run build-core`.
- **Load fails**: use absolute paths; ensure the YAML has an `ExperimentSetup`
  section and the TIFF directory has `.tif`/`.tiff` files; for ISR check the SPEC file.
- **Assistant can't connect**: check
  `curl -H "Authorization: Bearer $(cat ~/.irmo-agent/vllm_api_key)" http://localhost:8000/v1/models`
  (`irmo status` on the node, `ssh -N irmo` running here).
- **HTTP 401**: the API key file is missing or stale; copy it again from the node
  (gateway: `AIFAPIM_API_KEY` unset or wrong).
- **HTTP 406** (gateway): the web application firewall blocked the request; start a
  new chat and rephrase.
- **HTTP 404 from a Claude model** (gateway): transient regional failover; retry in a
  few minutes.
- **HTTP 404 `model ... does not exist`**: `[assistant.llm].model` differs from the
  model irmo serves; set it (or leave it empty to use the served one).
- **Sandbox blocked a file**: grant it with `/allow <path>` (add `rw` to write).
- **Rendering issues**: keep grid sizes reasonable (16–256 per axis).
- **Remote app won't load in the local browser**: check the tunnel port matches the
  port the app printed (it differs if 8765 was taken), the `ssh -N -L` command is still
  running, and `curl -I http://localhost:<port>/` on the remote machine answers.
  `bind: Address already in use` locally means another local port is needed (see
  [Running on a remote machine](remote.md)).


---

[← Documentation index](README.md) · [Project README](../README.md)
