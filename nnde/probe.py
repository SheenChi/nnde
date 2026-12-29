"""Optional local CPU verification. No repository imports in the server."""

import re, ast, json, math, os, sys, subprocess, tempfile, threading, time
from pathlib import Path
from .comparison import compare


def probe_environment(doc, docs, metadata):
    h = doc["hf"]
    src = docs.get(h.get("source"))
    imports = set()
    if src:
        for n in ast.parse(src[1]).body:
            if isinstance(n, ast.ImportFrom) and not n.level and n.module:
                imports.add(n.module.split(".")[0])
            if isinstance(n, ast.Import):
                imports.update(k.name.split(".")[0] for k in n.names)
    declared = []
    cfg = {}
    # Treat requirements as text. Never pass URLs, directives or package
    # names to a shell or an installer.
    for path, body in metadata.items():
        if path.endswith("requirements.txt"):
            lines = body.splitlines()
        elif path.endswith("pyproject.toml"):
            try:
                import tomllib

                lines = tomllib.loads(body).get("project", {}).get("dependencies", [])
            except (ImportError, ValueError, AttributeError):
                continue
        else:
            continue
        for row in lines if isinstance(lines, list) else []:
            if not isinstance(row, str):
                continue
            requirement = row.split("#")[0].strip()
            if re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}(?:[<>=!~0-9., *]{1,48})?", requirement
            ):
                declared.append(requirement)
    for name, text in metadata.items():
        if name.endswith(".json") and text:
            try:
                v = json.loads(text)
                if isinstance(v, dict):
                    cfg.update(v)
            except (ValueError, RecursionError):
                pass
    runtime = "unknown"
    for k in ("torch", "tensorflow", "keras", "jax", "paddle", "mindspore"):
        if k in imports:
            runtime = k
            break
    return (
        dict(
            framework=runtime,
            imports=sorted(imports)[:64],
            requirements=declared[:48],
            configFiles=list(metadata),
        ),
        cfg,
    )


def isolated(payload, python, timeout=36, extras=()):
    """Never forward credentials, PYTHONPATH, stdin handles or writable files."""
    worker = Path(__file__).with_name("cpu_worker.py")
    env = dict(
        PATH="/usr/bin:/bin",
        HOME="/nonexistent",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        LANG="en_US.UTF-8",
    )
    with tempfile.TemporaryDirectory() as folder:
        proc = subprocess.Popen(
            [str(python), "-IBS", str(worker), *extras],
            cwd=folder,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        exceeded = []

        def watch():
            while proc.poll() is None:
                try:
                    rss = int(
                        subprocess.check_output(
                            ["/bin/ps", "-p", str(proc.pid), "-o", "rss="],
                            stderr=subprocess.DEVNULL,
                            timeout=1,
                        ).strip()
                    )
                    if rss > 1500 * 1024:
                        exceeded.append(True)
                        proc.kill()
                        return
                except (ValueError, OSError, subprocess.SubprocessError):
                    pass
                time.sleep(0.12)

        if sys.platform == "darwin":
            threading.Thread(target=watch, daemon=True).start()
        # Worker protocol uses a bounded pipe, never a pickle or a repo path.
        buf = bytearray()

        def read():
            while chunk := proc.stdout.read(65536):
                if len(buf) + len(chunk) > 12 * 1024**2:
                    exceeded.append(True)
                    proc.kill()
                    return
                buf.extend(chunk)

        thread = threading.Thread(target=read, daemon=True)
        thread.start()

        def write():
            try:
                with proc.stdin as stream:
                    stream.write(payload)
            except OSError:
                pass

        threading.Thread(target=write, daemon=True).start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return dict(status="timeout")
        finally:
            thread.join(2)
            proc.stdout.close()
        if exceeded:
            return dict(status="budget")
        if proc.returncode:
            return dict(status="runtime-failed")
        try:
            result = json.loads(buf)
            if isinstance(result, dict) and isinstance(result.get("status"), str):
                return result
        except (ValueError, RecursionError):
            pass
        return dict(status="invalid-response")


def verify(doc, data, docs, metadata, interpreters=()):
    """Only the frozen graph's entry, never its predicted edges, enters the worker."""
    h = doc["hf"]
    h.pop("comparison", None)
    for e in doc["events"]:
        e.pop("verification", None)
    info = {"status": "unavailable"}
    h["probe"] = info
    try:
        env, cfg = probe_environment(doc, docs, metadata)
        info.update(env)
        entry = h["analysis"]["entry"]
        if not entry:
            info.update(status="no-entry")
            return doc
        if env["framework"] != "torch":
            info.update(status="framework")
            return doc
        if sys.platform not in ("linux", "darwin"):
            info.update(status="isolation")
            return doc
        prefix = h["analysis"].get("prefix") or ""
        shapes = {
            k.removeprefix(prefix + ".") if prefix else k: v["shape"]
            for k, v in data["weights"].items()
            if not prefix or k.startswith(prefix + ".")
        }
        if not shapes or sum(math.prod(v) for v in shapes.values()) > 100_000_000:
            info.update(status="budget")
            return doc
        files = {name: body for name, body in docs.values()}
        if len(files) != len(docs):
            info.update(status="ambiguous-source")
            return doc
        payload = json.dumps(
            dict(
                source=docs[h["source"]][0],
                entry=entry.split(".")[-2],
                files=files,
                config=cfg,
                weights=shapes,
                prefix=prefix,
                requirements=info["requirements"],
            )
        ).encode()
        if len(payload) > 10 * 1024**2:
            info.update(status="budget")
            return doc
        trials = []
        preferred = None
        extras = [
            token
            for pkg, token in (
                ("torchvision", "vision"),
                ("huggingface_hub", "hub"),
                ("einops", "rearrange"),
            )
            if pkg in env["imports"]
        ]
        for binary in dict.fromkeys([sys.executable, *filter(None, interpreters)]):
            try:
                result = isolated(payload, binary, extras=extras)
            except OSError:
                result = dict(status="runtime-failed")
            trials.append(result["status"])
            if result["status"] == "ok" and result.get("versionWarnings"):
                if preferred is None:
                    preferred = result
                continue
            if result["status"] not in (
                "dependency",
                "runtime-failed",
                "isolation",
                "version",
            ):
                break
        if preferred and (result["status"] != "ok" or result.get("versionWarnings")):
            result = preferred
        refs = result.pop("reference", None)
        info.update(result, attempts=trials)
        if info["status"] != "ok":
            return doc
        if not info.get("matched") or not refs or not refs["functions"]["edges"]:
            raise ValueError("empty")
        for mode in ("modules", "functions"):
            ref = refs[mode]
            if not all(
                isinstance(a, str)
                and isinstance(b, str)
                and a in ref["shapes"]
                and b in ref["shapes"]
                for a, b in ref["edges"]
            ):
                raise ValueError("invalid edges")
            if not all(
                isinstance(s, list)
                and all(
                    isinstance(u, list) and all(type(k) is int and k >= 0 for k in u)
                    for u in s
                )
                for s in ref["shapes"].values()
            ):
                raise ValueError("invalid shapes")
            reached = {x for x in ref["shapes"] if x.startswith("$in")}
            children = {}
            for a, b in ref["edges"]:
                children.setdefault(a, []).append(b)
            todo = list(reached)
            while todo:
                for b in children.get(todo.pop(), []):
                    if b not in reached:
                        reached.add(b)
                        todo.append(b)
            if not any(k.startswith("$out") for k in reached):
                raise ValueError("disconnected output")
            score = compare(doc, ref, mode == "functions", mode == "functions")
            info[mode] = {k: score[k] for k in ("tp", "fp", "fn", "wrong", "missed")}
        h["comparison"].update(
            inputs=info["inputs"], seeds=[37], device="cpu", randomWeights=True
        )
    except Exception as exc:
        h.pop("comparison", None)
        for e in doc["events"]:
            e.pop("verification", None)
        info.update(status="invalid-response", reason=type(exc).__name__)
    return doc
