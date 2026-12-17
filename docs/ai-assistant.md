# AI assistant

Click **💬 Ask Assistant** (top right) to open a draggable, resizable chat panel.
Replies render as Markdown. The assistant can:

![Assistant panel running sandboxed Python](images/assistant.jpg)

```mermaid
flowchart LR
    U(["🧑 You"]) -->|question| C["💬 Chat panel"]
    C --> M{"🤖 LLM<br/>irmo · NSLS-II gateway"}
    M -->|tool call| T["🛠️ Tools<br/>workflow · view_image<br/>analyze_data · beam center"]
    M -->|code| S["🔒 Sandboxed Python"]
    T --> M
    S --> M
    M -->|answer + images| C
```

- **Run the workflow** — set any UI parameter, load / build / regrid / view /
  crop / export, toggle layers, and browse directories
  (e.g. *"load CMS data from ~/data/run5 scans 10-40, build, regrid 200 and show it"*)
- **Look at the data** (`view_image`) — a snapshot of the current view, a detector
  frame, or the max over all frames is sent to a vision-capable model and shown in the chat
- **Measure the data** (`analyze_data`) — exact statistics, saturation hint, the
  brightest peaks with centroid, FWHM and integrated intensity (pixels for frames,
  Qx/Qy/Qz or H/K/L for the volume), and box integration
- **Find the beam center** (`find_beam_center`) — fits the center of the SAXS/WAXS
  rings (see below) and applies it only when the result is reliable
- **Run Python** (`run_python`, or type `/py <code>` yourself) in an **OS sandbox**
  (see below)

The same assistant is available in **Tomography** (`pixi run tomo`). There it can
open data (projections, tilt series, volumes, with angle range), list and add
pipeline operations (transforms, filters, reconstruction), edit their
parameters, enable/disable, reorder or remove them, run the pipeline or
reconstruction, adjust the 3D/slice display, and use `view_image` /
`analyze_data` / `run_python` on the projections and reconstructed volume
(e.g. *"load ~/data/prj.npy over 0-180°, add a gridrec reconstruction, run it and
show me the middle slice"*).

## Connecting the LLM

Settings are in [voxel/metadata.toml](../voxel/metadata.toml) `[assistant.llm]`.
Pick a provider with `provider = ...` there or `VOXEL_LLM_PROVIDER`:

| Provider | API | Default model | Key |
|---|---|---|---|
| `irmo` | OpenAI Chat Completions, via SSH tunnel | `nemotron-3.5-super-vl` | `~/.irmo-agent/vllm_api_key` |
| `nsls2` | NSLS-II AI Foundry gateway, OpenAI Responses (GPT, Llama) | `gpt-5.5` | `$AIFAPIM_API_KEY`, else `~/.config/voxel/aifapim_api_key` |
| `nsls2-claude` (default) | NSLS-II AI Foundry gateway, Anthropic Messages (Claude) | `claude-opus-4-8` | same |

**irmo** (Nemotron 3.5 Super VL, tool calling and images):

1. On the GPU node: `irmo start`, then `irmo connect --api` and paste the printed
   `Host irmo` block into `~/.ssh/config` on this computer.
2. Copy the API key (once): `mkdir -p ~/.irmo-agent && chmod 700 ~/.irmo-agent &&
   scp <node>:.irmo-agent/vllm_api_key ~/.irmo-agent/ && chmod 600 ~/.irmo-agent/vllm_api_key`
3. On this computer: `ssh -N irmo` (keep it running; forwards the API to `localhost:8000`).

In VS Code Remote-SSH set `"remote.autoForwardPorts": false`, otherwise VS Code may
grab port 8000 and the tunnel fails with `Address already in use`.

**NSLS-II AI Foundry gateway** (`hermes.nsls2.bnl.gov`, reachable from any network;
request a subscription key from DSSI). Store the key once in an owner-only file
(pasted at a hidden prompt, so it stays out of the shell history; never put it in the repo):

```bash
mkdir -p ~/.config/voxel && chmod 700 ~/.config/voxel
(umask 077; read -rs "k?API key: " && printf '%s\n' "$k" > ~/.config/voxel/aifapim_api_key; unset k)
VOXEL_LLM_PROVIDER=nsls2 pixi run start   # GPT (default provider is nsls2-claude)
VOXEL_LLM_PROVIDER=irmo pixi run start    # local Nemotron via irmo
```

`$AIFAPIM_API_KEY`, if set, takes precedence over the file. A key file readable by
other users is refused (`chmod 600` it).

**Switching models**: pick one from the menu under *Assistant* in the chat header,
or type `/model` (list) / `/model <name>` (switch, e.g. `/model claude-sonnet-4-6`).
The conversation is kept. The menu lists each provider's `models` in
[voxel/metadata.toml](../voxel/metadata.toml); add names from the gateway's list there.
`VOXEL_LLM_MODEL` sets the model at startup.

Environment variables override the file:

| Variable | Default | Purpose |
|---|---|---|
| `VOXEL_LLM_PROVIDER` | `nsls2-claude` | Provider section to use |
| `VOXEL_LLM_BASE_URL` | provider's `base_url` | LLM endpoint |
| `VOXEL_LLM_MODEL` | provider's `model` | Model id |
| `VOXEL_LLM_API_KEY` | provider's `api_key_env`, then `api_key_file` | API key |
| `VOXEL_LLM_API_KEY_FILE` | provider's `api_key_file` | File holding the key |
| `VOXEL_LLM_THINKING` | `0` | `1` enables reasoning (slower; irmo and `nsls2` reasoning models) |
| `VOXEL_LLM_TIMEOUT` | `600` | Request timeout (s) |

## Sandboxed Python

Code from the chat runs in a fresh interpreter from the project environment,
confined by the OS (`sandbox-exec` on macOS, `bwrap` on Linux; execution is
refused if neither is available):

- Allowed: the Python runtime and the `voxel` package (read-only), and a private
  scratch directory (cwd, HOME, TMPDIR; read-write)
- Blocked: every other file, the network, and launching other programs; the
  environment is scrubbed; CPU-time and file-size limits apply
- File access needs permission: the assistant must request paths and you
  approve each run (**Deny / Run once / Allow for session**). You can also
  manage grants yourself: `/allow <path> [rw]`, `/revoke <path>`, `/grants`.
  Granting `/` or your whole home directory is refused.

| Variable | Default | Purpose |
|---|---|---|
| `VOXEL_CHAT_PY_TIMEOUT` | `120` | Per-run time limit (s) |
| `VOXEL_CHAT_PY_AUTORUN` | `0` | `1` skips approval for runs that need no new file access |

Only expose the app on `localhost` while code execution is available.


---

[← Documentation index](README.md) · [Project README](../README.md)
