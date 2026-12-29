"""Build a standalone Static Space. Run from the project root with python -m deploy.build_space TARGET."""
import argparse
import shutil
from pathlib import Path

from nnde import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="New or empty directory")
    args = parser.parse_args()
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        parser.error("Choose an empty target directory.")
    here = Path(__file__).resolve().parent
    # Use an explicit allowlist. No project traces or user-supplied models.
    build(None, target / "index.html")
    for source in (here / "README.md", here.parent / "LICENSE", here.parent / "THIRD_PARTY.txt"):
        shutil.copyfile(source, target / source.name)


if __name__ == "__main__":
    main()
