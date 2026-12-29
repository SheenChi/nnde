"""Fail-closed local release command. No remote publication or checkpoint download."""

import argparse, gzip, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
from nnde import __version__

ROOT = Path(__file__).resolve().parents[1]


def digest(*dirs):
    h = hashlib.sha256()
    for folder in dirs:
        for path in sorted((ROOT / folder).rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.name != ".DS_Store"
            ):
                h.update(
                    path.relative_to(ROOT).as_posix().encode()
                    + b"\0"
                    + hashlib.sha256(path.read_bytes()).digest()
                )
    return h.hexdigest()


def public_files(root):
    manifest = root / "deploy/public-files.txt"
    if manifest.resolve() != manifest:
        raise ValueError("Release manifest must be a regular local file")
    names = manifest.read_text().splitlines()
    require(names and len(names) == len(set(names)), "empty or duplicate manifest")
    for name in names:
        path = root / name
        require(
            name and not name.startswith("/") and "\\" not in name
            and ":" not in name
            and not set(name.split("/")) & {"", ".", "..", ".git"}
            and path.resolve() == path and path.is_file(),
            f"Invalid release entry {name!r}",
        )
        yield name


def public_digest(root):
    digest = hashlib.sha256()
    for name in public_files(root):
        digest.update(name.encode() + b"\0" + hashlib.sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


def stage_public(root, folder):
    for name in public_files(root):
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)


def fingerprint():
    return dict(
        version=__version__,
        public=public_digest(ROOT),
        engine=digest("nnde"),
        checks=digest("deploy", "tests"),
        packaging=hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest(),
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def known():
    repos = set()

    def visit(o):
        if isinstance(o, dict):
            if "repo" in o and isinstance(o["repo"], str):
                repos.add(o["repo"].lower())
            for v in o.values():
                visit(v)
        elif isinstance(o, list):
            for v in o:
                visit(v)

    for p in (ROOT / "tests/baselines").glob("*.json*"):
        visit(
            json.loads(
                gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
            )
        )
    return repos


def check_fresh(rows, n):
    require(len(rows) == n >= 3, "missing holdouts")
    for r in rows:
        require(
            r["complete"]
            and r["prefix"]
            and r["registered"]
            and r["siblings"]
            and r["matched"],
            "incomplete or empty holdout",
        )
        require(
            not any(r[k] for k in ("unsupported", "indirect", "unseen")),
            "unverified active edges",
        )
        require(len(r["missed"]) + r["matched"] == r["siblings"], "bad denominator")
    require(
        10 * sum(r["matched"] for r in rows) >= 9 * sum(r["siblings"] for r in rows),
        "fresh coverage below 90%",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "verify", "package"])
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Freeze with an existing challenge for regression, not a blind evaluation",
    )
    args = parser.parse_args()
    if args.replay:
        require(args.command == "freeze", "--replay is a freeze option")
        args.replay = args.replay.resolve()
    run = args.run.resolve()
    require(
        run != ROOT
        and not any(
            (ROOT / k) == run or (ROOT / k) in run.parents
            for k in ("deploy", "tests", "nnde")
        ),
        "use a build directory outside tested sources",
    )
    os.chdir(ROOT)
    run.mkdir(exist_ok=True, parents=True)
    token = run / "freeze.json"
    if args.command == "freeze":
        require((ROOT / "tests/baselines/retained.json.gz").is_file(), "Run python -m deploy.fixtures first")
        meta = dict(time=time.time(), snapshot=fingerprint())
        if args.replay:
            replay = args.replay.read_bytes()
            meta["replay_sha256"] = hashlib.sha256(replay).hexdigest()
        with token.open("x") as f:
            json.dump(meta, f, indent=2)
        if args.replay:
            with (run / "challenge.json").open("xb") as out:
                out.write(replay)
        print(token.read_text())
        return

    def frozen():
        require(
            json.loads(token.read_text())["snapshot"] == fingerprint(),
            "code or tests changed after freeze",
        )

    frozen()
    specs = run / "challenge.json"
    data = json.loads(specs.read_text())
    expected = json.loads(token.read_text()).get("replay_sha256")
    if expected:
        require(
            hashlib.sha256(specs.read_bytes()).hexdigest() == expected, "replay changed"
        )
        print("Regression replay, not a fresh blind test")
    else:
        require(
            specs.stat().st_mtime_ns >= token.stat().st_mtime_ns, "select after freeze"
        )
    require(
        len(data) >= 3 and len({x["repo"].lower() for x in data}) == len(data),
        "use at least three distinct repos",
    )
    require(
        not known().intersection(x["repo"].lower() for x in data), "reused repository"
    )
    require(
        all(x["revision"] and x["config"].get("model_type") for x in data)
        and len({x["config"]["model_type"] for x in data}) == len(data),
        "use distinct model types with revisions",
    )
    inputs = hashlib.sha256(specs.read_bytes()).hexdigest()
    passed = run / "passed.json"

    def evidence():
        return dict(
            snapshot=fingerprint(),
            evaluation="replay" if expected else "blind",
            challenge=hashlib.sha256(specs.read_bytes()).hexdigest(),
            reports={
                s: hashlib.sha256((run / s).read_bytes()).hexdigest()
                for s in (
                    "results.json",
                    "forward.json",
                    "fresh/forward.json",
                    "debug.log",
                    "browser.log",
                    "unit.log",
                    "routes/compact.json",
                    "routes/spread.json",
                    "routes-browser.log",
                    "dynamic7/results.json",
                    "dynamic7/forward.json",
                    "controls-browser.log",
                    "dynamic7.log",
                    "ir.log",
                    "baseline.log",
                    "challenge.log",
                    "retained.log",
                    "retained/forward.json",
                    "repository.log",
                    "repository/records.json",
                    "repository8.log",
                    "paired.log",
                    "paired/report.json",
                    "paired/records.json",
                    "repository8/records.json",
                )
            },
        )

    if args.command == "package":
        require(json.loads(passed.read_text()) == evidence(), "gate evidence changed")
        dest = run / "dist"
        require(not dest.exists(), "output already exists")
        with TemporaryDirectory(dir=run) as tmp:
            staging = Path(tmp)
            folder = staging / "nnde"
            stage_public(ROOT, folder)
            require(public_digest(folder) == fingerprint()["public"], "staged files differ")
            shutil.make_archive(
                str(staging / ("NNDE-Source-" + __version__)),
                "zip",
                staging,
                folder.name,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-build-isolation",
                    "--disable-pip-version-check",
                    "-w",
                    staging,
                    folder,
                ],
                check=True,
            )
            space = staging / "space"
            subprocess.run(
                [sys.executable, "-m", "deploy.build_space", space], check=True
            )
            shutil.make_archive(
                str(staging / ("NNDE-Static-Space-" + __version__)), "zip", space
            )
            shutil.copyfile(
                space / "index.html", staging / ("NNDE-Viewer-" + __version__ + ".html")
            )
            frozen()
            require(json.loads(passed.read_text()) == evidence(), "gate changed")
            dest.mkdir()
            for p in staging.iterdir():
                if p.is_file():
                    shutil.move(p, dest / p.name)
        return
    passed.unlink(missing_ok=True)
    require(
        sys.flags.optimize == 0 and not os.environ.get("PYTHONOPTIMIZE"),
        "assertions required",
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", ""),
        PYTHONDONTWRITEBYTECODE="1",
    )

    def test(log, *cmd):
        print(log, flush=True)
        with (run / log).open("w") as out:
            subprocess.run(
                cmd, check=True, stdout=out, stderr=subprocess.STDOUT, env=env
            )
        return (run / log).read_text()

    py = sys.executable
    test("debug.log", py, "tests/verify_debug.py", run / "debug")
    test("ir.log", "node", "tests/ir.cjs")
    test("repository.log", py, "-S", "tests/verify_repository.py", run / "repository")
    test(
        "repository8.log", py, "-S", "tests/verify_repositories.py", run / "repository8"
    )
    test("paired.log", py, "-S", "tests/verify_paired.py", run / "paired")
    log = test("unit.log", py, "-m", "unittest", "discover", "-s", "tests", "-v")
    require(
        "test_rename " in log and "test_unseen_and_interrupted " in log,
        "missing required tests",
    )
    for line in log.splitlines():
        if "... skipped" in line:
            require("test_multimodal (test_regression." in line, "core tests skipped")
    test("routes.log", py, "tests/verify_routes.py", run / "routes")
    test(
        "routes-browser.log",
        "node",
        "tests/route-browser.cjs",
        run / "routes/routes.html",
    )
    test("dynamic7.log", py, "tests/verify_dynamic.py", run / "dynamic7")
    test(
        "controls-browser.log",
        "node",
        "tests/control-browser.cjs",
        run / "dynamic7/controls.html",
    )
    test("vision.log", py, "tests/blind.py", run, "104729", "8")
    test("meta.log", py, "tests/blind_forward.py", run)
    test("baseline.log", py, "tests/check_neutral.py", run)
    with gzip.open(ROOT / "tests/baselines/retained.json.gz") as stream:
        retained = json.load(stream)
    payload = run / "retained.json"
    payload.write_text(json.dumps(retained))
    test("retained.log", py, "tests/blind_forward.py", run / "retained", payload)
    previous = json.loads((run / "retained/forward.json").read_text())
    check_fresh(previous, len(retained))
    for ref, row in zip(retained, previous, strict=True):
        require(
            not row["missed"] and all(row[k] == v for k, v in ref["reference"].items()),
            "first blind round regression",
        )
    test("challenge.log", py, "tests/blind_forward.py", run / "fresh", specs)
    rows = json.loads((run / "fresh/forward.json").read_text())
    test(
        "browser.log",
        "node",
        "tests/blind-browser.cjs",
        run / "blind.html",
        run / "forward.html",
        run / "retained/forward.html",
        run / "fresh/forward.html",
        run / "dynamic7/forward.html",
    )
    check_fresh(rows, len(data))
    require(
        not any(r.get("localOnly") for r in rows),
        "new unverified local definitions require review",
    )
    frozen()
    require(
        inputs == hashlib.sha256(specs.read_bytes()).hexdigest(), "changed challenge"
    )
    passed.write_text(json.dumps(evidence(), indent=2))
    print("PASS", passed)


if __name__ == "__main__":
    main()
