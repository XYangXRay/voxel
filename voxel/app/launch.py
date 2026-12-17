"""Start a Trame server, with help for viewing it from a remote SSH machine.

The server stays bound to ``localhost`` (the app can execute code), so a
browser on another computer reaches it through an SSH tunnel. When launched
over SSH this prints the tunnel command and does not try to open a browser on
the remote machine (unless ``$BROWSER`` is set, e.g. a VS Code Remote-SSH
terminal, whose helper opens the URL locally and forwards the port).
"""

import getpass
import os
import socket


def is_ssh_session() -> bool:
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_CLIENT"))


def tunnel_instructions(port: int, host: str = "localhost") -> str:
    remote = socket.getfqdn() or socket.gethostname()
    user = getpass.getuser()
    target = "localhost" if host in ("localhost", "127.0.0.1", "0.0.0.0", "::", "") else host
    return "\n".join(
        [
            "",
            f"Voxel is running on the remote machine {remote} (port {port}).",
            "To open it in a browser on your local computer, run there:",
            "",
            f"    ssh -N -L {port}:{target}:{port} {user}@{remote}",
            "",
            f"then browse to http://localhost:{port}/",
            "(VS Code Remote-SSH: add the port in the Ports panel instead.)",
            "",
        ]
    )


REMOTE_DEFAULT_PORT = 8765


def _port_is_free(port: int, host: str) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host if host != "localhost" else "127.0.0.1", port))
        except OSError:
            return False
    return True


def start_server(server, port: int, host: str, open_browser: bool = True) -> None:
    if is_ssh_session():
        # A stable port keeps the tunnel command reusable between runs; fall
        # back to an auto-picked port if another user already holds it.
        if port == 0 and _port_is_free(REMOTE_DEFAULT_PORT, host):
            port = REMOTE_DEFAULT_PORT
        if not os.environ.get("BROWSER"):
            open_browser = False
        server.controller.on_server_ready.add(
            lambda **_: print(tunnel_instructions(server.port, host), flush=True)
        )
    server.start(port=port, host=host, open_browser=open_browser)
