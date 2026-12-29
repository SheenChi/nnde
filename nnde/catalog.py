"""Metadata-only checkpoint directory reader. No pickle loads, imports or checkpoint code."""

import json, pickletools, re, struct, urllib.parse, urllib.request, zlib
from dataclasses import dataclass

ROOT = "https://huggingface.co/"
LIMIT = 12 * 1024 * 1024
PART = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"


class Restricted(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not (
            host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co"))
        ):
            raise ValueError("不支持此外部存储域名")
        next_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if next_request is not None and req.get_method() == "HEAD":
            next_request.method = "HEAD"
        return next_request


@dataclass(frozen=True)
class Symbol:
    name: str


@dataclass(frozen=True)
class Descriptor:
    shape: tuple
    dtype: str


def state_dict(payload):
    """Interpret only inert typed storage and contiguous state-dict descriptors.
    GLOBAL stays a string token; REDUCE never calls the referenced object.
    """
    stack = []
    marks = []
    memo = {}
    nodes = 0
    dtypes = {
        "Float": "F32",
        "Half": "F16",
        "Double": "F64",
        "BFloat16": "BF16",
        "Long": "I64",
        "Int": "I32",
        "Short": "I16",
        "Char": "I8",
        "Byte": "U8",
        "Bool": "BOOL",
    }
    invalid = "不支持这种 PyTorch 元数据，请提供 Safetensors 或静态索引"
    for opcode, arg, _ in pickletools.genops(payload):
        nodes += 1
        if nodes > 1500000 or len(stack) > 150000 or len(marks) > 80:
            raise ValueError(invalid)
        op = opcode.name
        if op in ("PROTO", "FRAME"):
            continue
        if op == "STOP":
            break
        if op in (
            "BINUNICODE",
            "SHORT_BINUNICODE",
            "BINFLOAT",
            "BININT",
            "BININT1",
            "BININT2",
            "LONG1",
            "NEWFALSE",
            "NEWTRUE",
            "NONE",
        ):
            if isinstance(arg, str) and len(arg) > 4096:
                raise ValueError(invalid)
            stack.append(arg)
        elif op == "GLOBAL":
            stack.append(Symbol(arg))
        elif op == "MARK":
            marks.append(len(stack))
        elif op in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            memo[len(memo) if arg is None else arg] = stack[-1]
        elif op in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif op == "EMPTY_TUPLE":
            stack.append(())
        elif op == "EMPTY_LIST":
            stack.append([])
        elif op in ("APPEND", "APPENDS"):
            start = marks.pop() if op == "APPENDS" else len(stack) - 1
            items = stack[start:]
            del stack[start:]
            if (
                not stack
                or type(stack[-1]) is not list
                or len(stack[-1]) + len(items) > 150000
            ):
                raise ValueError(invalid)
            stack[-1].extend(items)
        elif op == "EMPTY_DICT":
            stack.append({})
        elif op in ("TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"):
            start = marks.pop() if op == "TUPLE" else len(stack) - int(op[-1])
            vals = tuple(stack[start:])
            del stack[start:]
            stack.append(vals)
        elif op == "BINPERSID":
            desc = stack.pop()
            if (
                type(desc) != tuple
                or desc[0] != "storage"
                or not isinstance(desc[1], Symbol)
            ):
                raise ValueError(invalid)
            dtype = dtypes[desc[1].name.removeprefix("torch ").removesuffix("Storage")]
            stack.append(Symbol(dtype))
        elif op == "REDUCE":
            values = stack.pop()
            sym = stack.pop()
            if not isinstance(sym, Symbol) or type(values) != tuple:
                raise ValueError(invalid)
            if sym.name == "collections OrderedDict" and not values:
                stack.append({})
            elif sym.name in (
                "torch._utils _rebuild_tensor_v2",
                "torch._utils _rebuild_tensor",
            ):
                storage, offset, shape = values[:3]
                if (
                    not isinstance(storage, Symbol)
                    or storage.name not in dtypes.values()
                    or type(shape) != tuple
                    or len(shape) > 64
                    or not all(type(n) == int and 0 <= n < 2**53 for n in shape)
                ):
                    raise ValueError(invalid)
                stack.append(Descriptor(shape, storage.name))
            else:
                raise ValueError(invalid)
        elif op in ("SETITEM", "SETITEMS"):
            start = marks.pop() if op == "SETITEMS" else len(stack) - 2
            pairs = stack[start:]
            del stack[start:]
            if len(pairs) % 2 or type(stack[-1]) != dict:
                raise ValueError(invalid)
            for i in range(0, len(pairs), 2):
                key = pairs[i]
                if type(key) not in (str, int) or key in stack[-1]:
                    raise ValueError(invalid)
                stack[-1][key] = pairs[i + 1]
        elif op == "BUILD":
            stack.pop()  # Ignore OrderedDict version metadata.
        else:
            raise ValueError(invalid)
    if len(stack) == 1 and type(stack[0]) is dict:
        nested = [
            v
            for v in stack[0].values()
            if type(v) is dict
            and v
            and all(isinstance(t, Descriptor) for t in v.values())
        ]
        if len(nested) == 1 and not any(
            isinstance(v, Descriptor) for v in stack[0].values()
        ):
            stack[0] = nested[0]
    if (
        len(stack) != 1
        or type(stack[0]) != dict
        or not stack[0]
        or not all(
            type(k) is str and isinstance(v, Descriptor) for k, v in stack[0].items()
        )
    ):
        raise ValueError(invalid)
    return {k: dict(shape=t.shape, dtype=t.dtype) for k, t in stack[0].items()}


def zip_manifest(read, total):
    # Fixed-size EOCD without an archive comment. Larger/ZIP64-only
    # archives are explicitly unsupported, never fetch a full storage.
    sig, _, _, _, count, size, offset, comment = struct.unpack(
        "<4s4H2IH", read(total - 22, 22)
    )
    if sig != b"PK\x05\x06" or comment or size > LIMIT or offset + size > total - 22:
        raise ValueError("不支持该 ZIP 目录")
    table = read(offset, size)
    pos = 0
    for _ in range(count):
        if table[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError("ZIP 目录错误")
        crc, n, raw, nl, xl, cl = struct.unpack_from("<IIIHHH", table, pos + 16)
        name = table[pos + 46 : pos + 46 + nl]
        if name.split(b"/")[-1] == b"data.pkl":
            if (
                raw != n
                or not 0 < n <= LIMIT
                or struct.unpack_from("<H", table, pos + 10)[0] != 0
            ):
                raise ValueError("不支持压缩的元数据")
            start = struct.unpack_from("<I", table, pos + 42)[0]
            local = read(start, 30)
            fn, extra = struct.unpack_from("<HH", local, 26)
            if (
                local[:4] != b"PK\x03\x04"
                or fn != nl
                or start + 30 + fn + extra + n > offset
            ):
                raise ValueError("ZIP 本地头无效")
            metadata = read(start + 30 + fn + extra, n)
            if zlib.crc32(metadata) != crc:
                raise ValueError("元数据校验失败")
            return state_dict(metadata)
        pos += 46 + nl + xl + cl
    raise ValueError("未找到独立张量目录")


def catalog(source, file=None, revision=None, *, include_paths=False):
    query = urllib.parse.urlsplit(source.strip())
    if query.scheme and (query.scheme != "https" or query.netloc != "huggingface.co"):
        raise ValueError("仅支持公开的 Hugging Face 仓库")
    match = re.fullmatch(
        rf"({PART}/{PART})(?:/(?:tree|blob|resolve)/({PART})(?:/(.+))?)?",
        query.path.strip("/"),
    )
    if not match or ".." in query.path:
        raise ValueError("仓库路径错误")
    repo, branch, sub = match.groups()
    if sub:
        sub = urllib.parse.unquote(sub, errors="strict")
        if ".." in sub:
            raise ValueError("Invalid file path")
    if revision and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("版本无效")
    branch = revision or branch or "main"
    opener = urllib.request.build_opener(Restricted)
    audit = []

    def fetch(url, limit, offset=None):
        start = None if offset is None else f"bytes={offset}-{offset+limit-1}"
        if limit <= 0 or limit > LIMIT or (offset is not None and offset < 0):
            raise ValueError("元数据超过上限")
        with opener.open(
            urllib.request.Request(url, headers={"Range": start} if start else {}),
            timeout=18,
        ) as r:
            if start and (
                r.status != 206
                or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-{offset+limit-1}/"
                )
            ):
                raise ValueError("服务器不支持分段读取")
            buf = r.read(limit + 1)
            if len(buf) > limit or start and len(buf) != limit:
                raise ValueError("元数据长度错误")
        audit.append(dict(url=url, range=start, bytes=len(buf)))
        return buf

    api = json.loads(
        fetch(
            ROOT
            + "api/models/"
            + repo
            + ("/revision/" + branch if branch != "main" else ""),
            4 * 1024**2,
        )
    )
    rev = api["sha"]
    if not re.fullmatch("[0-9a-f]{40}", rev) or revision and rev != revision:
        raise ValueError("模型版本变化")
    paths = [x["rfilename"] for x in api["siblings"]]
    if sub and sub.endswith("config.json"):
        sub = sub.rpartition("/")[0]
    choices = [
        f
        for f in paths
        if (not sub or f == sub or f.startswith(sub + "/"))
        and f.endswith((".bin", ".safetensors", ".pt", ".pth", ".ckpt"))
        and ".." not in f
        and all(re.fullmatch(r"[\w][\w .=+()-]*", s) for s in f.split("/"))
    ]
    indexes = [
        f
        for f in paths
        if (not sub or f == sub or f.startswith(sub + "/"))
        and f.endswith((".bin.index.json", ".safetensors.index.json"))
        and ".." not in f
        and all(re.fullmatch(r"[\w][\w .=+()-]*", s) for s in f.split("/"))
    ]
    if indexes:
        # Never report one shard as a complete checkpoint.
        prefixes = [f.split(".")[0] for f in indexes]
        choices = indexes + [
            n
            for n in choices
            if not (
                re.search(r"-\d+-of-\d+\.", n)
                and any(n.startswith(prefix + "-") for prefix in prefixes)
            )
        ]
    if not choices:
        raise ValueError("未找到可读取的 PyTorch 或 Safetensors 检查点")
    if file is None and len(choices) > 1:
        return dict(files=choices, revision=rev)
    file = file or choices[0]
    if file not in choices:
        raise ValueError("无效的文件选择")
    encoded = urllib.parse.quote(file, safe="/")
    url = ROOT + repo + "/resolve/" + rev + "/" + encoded

    def read(offset, n):
        return fetch(url, n, offset)

    if file in indexes:
        mapping = json.loads(
            fetch(ROOT + repo + "/raw/" + rev + "/" + encoded, LIMIT)
        ).get("weight_map")
        if not isinstance(mapping, dict) or not mapping or len(mapping) > 60000:
            raise ValueError("无效分片索引")
        weights = {name: dict(shape=[], dtype="unknown") for name in mapping}
        fmt = "Shard index"
    elif not file.endswith(".safetensors"):
        # The initial size comes from a metadata-only HEAD request.
        with opener.open(urllib.request.Request(url, method="HEAD"), timeout=18) as r:
            total = int(r.headers.get("Content-Length", "0"))
        if total <= 22:
            raise ValueError("文件大小未知")
        weights = zip_manifest(read, total)
        fmt = "PyTorch ZIP"
    else:
        size = struct.unpack("<Q", read(0, 8))[0]
        weights = json.loads(read(8, size))
        weights.pop("__metadata__", None)
        fmt = "Safetensors"
    if not isinstance(weights, dict) or not weights or len(weights) > 60000:
        raise ValueError("张量目录为空或超过上限")
    for name, d in weights.items():
        if (
            not isinstance(d, dict)
            or not isinstance(d.get("dtype"), str)
            or not re.fullmatch("[A-Za-z0-9_]{1,32}", d["dtype"])
            or not isinstance(d.get("shape"), (tuple, list))
            or len(d["shape"]) > 64
            or not all(type(n) is int and 0 <= n < 2**53 for n in d["shape"])
        ):
            raise ValueError("无效张量描述")
    return dict(
        **(dict(repo=repo, paths=paths) if include_paths else {}),
        id=repo + (" · " + file if len(choices) > 1 else ""),
        file=file,
        weights=weights,
        revision=rev,
        config=dict(model_type=fmt),
        src=None,
        audit=audit,
        inventory=True,
        format=fmt,
    )
