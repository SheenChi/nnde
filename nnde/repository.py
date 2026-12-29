"""Discover versioned checkpoints and read source as text. No ML runtime."""

import concurrent.futures
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import PurePosixPath

from .catalog import catalog, PART, ROOT
from .source_flow import graph
from .source_semantics import entries

MAX_FILES = 40
MAX_BYTES = 512 * 1024
REV = r"[a-f0-9]{40}"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _get(url, limit):
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or p.netloc not in {
        "api.github.com",
        "raw.githubusercontent.com",
        "huggingface.co",
    }:
        raise ValueError("Invalid source host")
    with urllib.request.build_opener(NoRedirect).open(url, timeout=10) as response:
        body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError("metadata budget")
    return body.decode("utf-8")


def safe(name):
    return (
        len(name) < 280
        and ".." not in name
        and all(re.fullmatch(PART, p) for p in name.split("/"))
    )


def discover(manifest, paths, fetch=_get, *, metadata=None):
    repo = manifest["repo"]
    rev = manifest["revision"]
    base = ROOT + repo + "/raw/" + rev + "/"
    audit = manifest["audit"]
    start = time.monotonic()

    def text(url, limit=MAX_BYTES):
        if time.monotonic() - start > 50:
            return ""
        try:
            data = fetch(url, limit)
            audit.append(dict(url=url, bytes=len(data.encode()), range=None))
            return data
        except (OSError, ValueError):
            return ""

    parent = manifest["file"].rpartition("/")[0]
    folders = {"", parent}
    configs = [
        p
        for p in paths
        if safe(p)
        and p.rpartition("/")[0] in folders
        and re.fullmatch(
            r"(config|model|hparams|hyperparams|hyper_parameters|params)(\.[\w-]+)?\.(json|toml|yaml|yml)",
            PurePosixPath(p).name,
            re.I,
        )
    ][:6]
    if "README.md" in paths:
        configs.append("README.md")
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        meta = dict(zip(configs, pool.map(lambda f: text(base + f), configs)))
    readme = meta.pop("README.md", "")
    if metadata is not None:
        metadata.update(meta)
        specs = [
            name
            for name in paths
            if safe(name)
            and name.rpartition("/")[0] in folders
            and PurePosixPath(name).name in ("requirements.txt", "pyproject.toml")
        ][:4]
        if specs:
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                metadata.update(
                    zip(specs, pool.map(lambda name: text(base + name, 65536), specs))
                )
    hints = "\n".join(meta.values())
    declared = entries(meta)
    clues = set(re.findall(r'["\x27]([a-zA-Z_]\w{3,40})["\x27]', hints))

    def rank(path):
        stem = PurePosixPath(path).stem
        priority = any(
            d.rsplit(".", 1)[0].replace(".", "/") + ".py" == path for d in declared
        )
        return (
            -int(priority),
            -int(bool(re.search(r"(?:^|/)(?:models?|modules?|networks?|nn)/", path))),
            -int(any(t.lower() in path.lower() for t in clues)),
            -int(
                bool(
                    re.search(
                        "model|network|block|layer|module|component|encoder|decoder",
                        stem,
                    )
                )
            ),
            len(path),
            path,
        )

    docs = {}

    def collect(files, url):
        py = [
            p
            for p in files
            if p.endswith(".py")
            and safe(p)
            and not re.search(
                r"(^|/)(?:tests?|examples?|docs?|benchmarks?|__pycache__)/", p
            )
            and not p.endswith("/__init__.py")
        ]
        chosen = sorted(py, key=rank)[: MAX_FILES - len(docs)]
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for path, body in zip(chosen, pool.map(lambda p: text(url + p), chosen)):
                if body and "class " in body and "def " in body:
                    docs[url + path] = (path, body)

    collect(paths, base)
    if not any(re.search(r"def\s+forward\s*\(", s) for _, s in docs.values()):
        # Only follow the primary project linked by the model card, and pin
        # source URLs to the tree SHA of that project. Never import the code.
        refs = Counter(re.findall(r"https://github\.com/([\w-]+/[\w.-]+)", readme))
        refs = {k.removesuffix(".git"): v for k, v in refs.items() if safe(k)}
        if refs:

            def weight(k):
                name = k.split("/")[-1].lower()
                return (
                    name in repo.lower()
                    or any(d.split(".")[0].lower() == name for d in declared),
                    refs[k],
                )

            primary = max(refs, key=weight)
            if weight(primary)[0] or len(refs) == 1 or refs[primary] > 1:
                data = text(
                    "https://api.github.com/repos/"
                    + primary
                    + "/git/trees/HEAD?recursive=1",
                    4 * 1024**2,
                )
                try:
                    tree = json.loads(data)
                except ValueError:
                    tree = {}
                revision = tree.get("sha", "")
                if re.fullmatch(REV, revision):
                    collect(
                        [
                            i["path"]
                            for i in tree.get("tree", [])
                            if i.get("type") == "blob" and i.get("size", 0) < MAX_BYTES
                        ],
                        "https://raw.githubusercontent.com/"
                        + primary
                        + "/"
                        + revision
                        + "/",
                    )
    audit.sort(key=lambda r: (r["url"], str(r["range"])))
    return docs, declared, clues


def analyze(source, file=None, revision=None, *, check=False, interpreters=()):
    data = catalog(source, file, revision, include_paths=True)
    if "files" in data:
        return data
    paths = data.pop("paths")
    metadata = {}
    docs, declared, clues = discover(data, paths, metadata=metadata if check else None)
    doc = graph(data, docs, declared, clues)
    if check:
        from .probe import verify

        return verify(doc, data, docs, metadata, interpreters)
    return doc
