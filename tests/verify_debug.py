"""Exercise the release viewer offline using real success and failure traces."""

from pathlib import Path
import subprocess
import sys
from nnde import build, validate
from nnde.trace import capture_script


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    build(None, folder / "demo.html")
    for name, file, source in [
        (
            "bad",
            "fault.py",
            """import torch
from torch import nn
class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(3,4)
        self.b=nn.Linear(5,2)
    def forward(self,x):
        return self.b(self.a(x).relu())
Stage()(torch.ones(2,3))
""",
        ),
        (
            "nan",
            "nan.py",
            """import torch
x=torch.tensor([1.,2.,0.,-2.])
(x / (x-x)).relu().mean()
""",
        ),
    ]:
        path = folder / file
        path.write_text(source)
        record = capture_script(path, source=True, retain_failure=True)
        validate(record)
        build(record, folder / (name + ".html"))
    subprocess.run(["node", "tests/debug-browser.cjs", folder], check=True)
    subprocess.run(["node", "tests/diff-browser.cjs", folder / "demo.html"], check=True)
    subprocess.run(["node", "tests/runtime.cjs", folder / "demo.html"], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
