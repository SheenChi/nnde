"""Live URL → local HTTP server → rendered graph, with site packages disabled."""

from pathlib import Path
import json, os, socket, subprocess, sys, time, urllib.request
from nnde import build


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    server = subprocess.Popen(
        [sys.executable, "-S", "-m", "nnde", "serve", "--port", str(port)]
    )
    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(url, timeout=3) as reply:
                    reply.read()
                    break
            except OSError:
                if server.poll() is not None:
                    raise
                time.sleep(0.1)
        raw = folder / "records.json"
        subprocess.run(
            ["node", "tests/test-catalog.cjs", url, str(raw)],
            check=True,
            env=dict(os.environ, V=str(folder)),
        )
        records = json.loads(raw.read_text())
        page = build(records[0], folder / "source.html", examples=records[1:])
        subprocess.run(
            ["node", "tests/blind-browser.cjs", page],
            check=True,
            env=dict(os.environ, NNDE_SOURCE_TEST="1"),
        )
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
