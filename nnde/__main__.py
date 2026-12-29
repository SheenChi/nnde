import argparse
import json
from pathlib import Path

from . import build, validate


def main():
    parser = argparse.ArgumentParser(
        prog="nnde", description="Trace an eager PyTorch project or inspect ONNX."
    )
    actions = parser.add_subparsers(dest="action", required=True)
    service = actions.add_parser("serve", help="Serve a loopback-only Forward viewer")
    service.add_argument("--port", type=int, default=8765)
    service.add_argument("--example", action="append", type=Path, default=[])
    service.add_argument(
        "--fallback-python",
        type=Path,
        help="Alternate local environment for unregistered architectures",
    )
    service.add_argument(
        "--fallback-library",
        action="append",
        default=[],
        help="Trusted module in the alternate environment",
    )
    service.add_argument(
        "--extra-python",
        action="append",
        type=Path,
        default=[],
        help="Additional trusted Forward interpreter to try when an architecture is unregistered",
    )
    meta = actions.add_parser("forward", help="Trace a config-only synthetic prefill")
    for sub in (service, meta):
        sub.add_argument(
            "--library",
            action="append",
            default=[],
            help="Trusted installed model module (never a Hub URL)",
        )
    meta.add_argument("path", help="HF repo, URL or local config.json")
    meta.add_argument("--tokens", type=int, default=16)
    meta.add_argument(
        "--scenario",
        choices=("strict", "spread", "compact"),
        default="strict",
        help="Opt-in synthetic Top-K assignments for shape exploration",
    )
    meta.add_argument(
        "--decisions",
        default="",
        help="Optional ordered bits for unknown scalar boolean reads",
    )
    meta.add_argument("--frames", type=int)
    meta.add_argument("--valid", type=int)
    meta.add_argument("--json", type=Path)
    meta.add_argument("-o", "--output", type=Path, default=Path("forward.html"))
    viewer = actions.add_parser("viewer", help="Build a standalone offline ONNX viewer")
    viewer.add_argument("-o", "--output", default="viewer.html", type=Path)
    viewer.add_argument("--embed", type=Path, help="Embed a trusted ONNX model")
    viewer.add_argument("--inputs", type=Path, help="Embed an NPZ and run on page load")
    viewer.add_argument("--input-label", help="Label describing the test input")
    viewer.add_argument("--title", help="Display name for the embedded model")
    for cmd, help in [
        ("run", "Run a trusted Python entry point and record its tensor graph"),
        ("open", "Read an ONNX model or v2 JSON trace"),
    ]:
        sub = actions.add_parser(cmd, help=help)
        sub.add_argument("-o", "--output", default="flow.html", type=Path)
        sub.add_argument("--json", type=Path, help="Also write a portable v2 trace")
        sub.add_argument(
            "--sample",
            type=int,
            default=8,
            metavar="N",
            help="N × N preview, 0 for metadata only",
        )
        sub.add_argument("--title", help="Display name for this recording")
        sub.add_argument(
            "--also",
            action="append",
            default=[],
            metavar="FILE.json",
            help="Add another v2 recording to the switcher",
        )
        sub.add_argument(
            "--browser", action="store_true", help="Open the result in a browser"
        )
        if cmd == "run":
            sub.add_argument(
                "--root",
                type=Path,
                help="Project root, defaults to the script directory",
            )
            sub.add_argument(
                "--source",
                action="store_true",
                help="Include executed source lines from the project directory",
            )
            sub.add_argument("--limit", type=int, default=100000)
            sub.add_argument(
                "-m",
                "--module",
                action="store_true",
                help="Run a dotted package entry point as python -m",
            )

            sub.add_argument("path", type=Path)
            sub.add_argument("args", nargs=argparse.REMAINDER)
        else:
            sub.add_argument(
                "--inputs",
                type=Path,
                help="Run ONNX using arrays keyed by input name in an NPZ",
            )
            sub.add_argument("path", type=Path)
    repo = actions.add_parser(
        "repository",
        help="Inspect public HF checkpoint metadata and Python source without ML dependencies",
    )
    repo.add_argument("source")
    repo.add_argument("--file")
    repo.add_argument(
        "--verify",
        action="store_true",
        help="Run selected repository definitions in an isolated CPU worker, using synthetic inputs",
    )
    repo.add_argument(
        "--fallback-python",
        type=Path,
        help="Additional trusted Python interpreter for CPU verification",
    )
    repo.add_argument("--revision")
    repo.add_argument("-o", "--output", type=Path, default=Path("flow.html"))
    repo.add_argument("--json", type=Path)
    diff = actions.add_parser("diff", help="Compare full PyTorch and ONNX activations")
    diff.add_argument(
        "factory",
        help="Trusted local module:factory returning an eval model or (model, args)",
    )
    diff.add_argument("onnx", type=Path)
    diff.add_argument("--inputs", type=Path, help="NPZ keyed by ONNX input name")
    diff.add_argument(
        "--input-names", nargs="+", help="ONNX names in PyTorch argument order"
    )
    diff.add_argument(
        "--output-names", nargs="+", help="ONNX names in PyTorch return order"
    )
    diff.add_argument("--atol", type=float, default=1e-4)
    diff.add_argument("--rtol", type=float, default=1e-4)
    diff.add_argument(
        "--limit-mib", type=int, default=512, help="PyTorch activation copy budget"
    )
    diff.add_argument("--json", type=Path)
    diff.add_argument("-o", "--output", type=Path, default=Path("diff.html"))
    diff.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="Exit with status 1 on deviation after saving",
    )
    a = parser.parse_args()
    if a.action == "diff":
        from .diff import command

        try:
            command(a)
        except (ValueError, KeyError, ImportError, TypeError, OSError) as error:
            parser.error(str(error))
        return
    if a.action == "repository":
        from .repository import analyze

        try:
            doc = analyze(
                a.source,
                a.file,
                a.revision,
                check=a.verify,
                interpreters=[a.fallback_python],
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if "files" in doc:
            print(json.dumps(doc, indent=2))
            parser.exit(2, "Select a checkpoint with --file PATH\n")
        if a.verify:
            print(json.dumps(doc["hf"]["probe"], ensure_ascii=False))
        if a.json:
            a.json.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        build(doc, a.output)
        print(doc["hf"]["analysis"]["entry"] or "Structure only", a.output)
        return
    if a.action == "serve":
        from .service import serve

        serve(
            a.port,
            a.library,
            a.example,
            a.fallback_python,
            a.fallback_library,
            a.extra_python,
        )
        return
    if a.action == "forward":
        from .service import run

        files = [Path(a.path).resolve(), a.output.resolve()]
        if a.json:
            files.append(a.json.resolve())
        if len(files) != len(set(files)):
            parser.error("Choose distinct paths")
        try:
            d = run(
                a.path,
                a.library,
                local=True,
                tokens=a.tokens,
                frames=a.frames,
                valid=a.valid,
                scenario=a.scenario,
                decisions=a.decisions,
            )
            if a.json:
                a.json.write_text(
                    json.dumps(
                        d, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    ),
                    encoding="utf-8",
                )
            build(d, a.output)
            if not d["forward"]["complete"]:
                print(d["warnings"][0])
        except Exception as e:
            parser.error(str(e))
        print(
            d["name"],
            len(d["forward"]["rows"]),
            "module calls",
            len(d["events"]),
            "events",
            a.output.resolve(),
        )
        return
    if a.action == "viewer":
        try:
            build(
                None,
                a.output,
                embed=a.embed,
                inputs=a.inputs,
                title=a.title,
                input_label=a.input_label,
            )
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(a.output.resolve())
        return
    if not 0 <= a.sample <= 64:
        parser.error("--sample must be between 0 and 64")
    sources = {a.path.resolve(), *(Path(f).resolve() for f in a.also)}
    if getattr(a, "inputs", None):
        sources.add(a.inputs.resolve())
    if a.output.resolve() in sources or (
        a.json and a.json.resolve() in sources | {a.output.resolve()}
    ):
        parser.error("Choose different paths for input and outputs")
    if a.action == "run":
        from .trace import capture_script

        if a.limit < 1:
            parser.error("--limit must be positive")
        data = capture_script(
            a.path,
            a.args,
            side=a.sample,
            limit=a.limit,
            source=a.source,
            root=a.root,
            module=a.module,
            retain_failure=True,
        )

    elif a.path.suffix.lower() == ".onnx":
        from .onnx_io import read

        data = read(a.path, a.inputs, a.sample)
    elif a.path.suffix.lower() == ".json":
        data = json.loads(a.path.read_text(encoding="utf-8"))
    else:
        parser.error(
            "Use run for Python projects, open for ONNX or JSON. Bare state dicts do not describe a graph."
        )
    if a.title:
        data["name"] = a.title
    validate(data)
    if a.json:
        a.json.write_text(
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            encoding="utf-8",
        )
    build(data, a.output, examples=a.also)
    print(
        f"NNDE · {len(data['events'])} events · {len(data['calls'])} calls · {a.output.resolve()}"
    )
    for note in data["warnings"]:
        print("Warning:", note)
    if a.browser:
        import webbrowser

        webbrowser.open(a.output.resolve().as_uri())
    if a.action == "run" and (data.get("blocked") or data.get("failure")):
        reason = data.get("failure") or data["blocked"]["error"]
        parser.exit(1, "Partial trace saved · " + str(reason) + "\n")


if __name__ == "__main__":
    main()
