"""One config-only prefill. No checkpoint loader or Hub Python code."""

import copy
import importlib
import inspect
import math
import re
import time
from pathlib import Path
from contextlib import nullcontext, ExitStack
from unittest.mock import patch

import torch
import transformers as hf
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode
from .trace import capture, leaves, storage, registered_structure
from . import validate
from .controls import IndexPlan


class UnsupportedInputs(ValueError):
    """The automatic planner cannot satisfy the forward contract."""


class MissingImageSize(ValueError):
    """The selected input needs dimensions from processor metadata."""


def bounded(n, maximum, label):
    if type(n) is not int or not 1 <= n <= maximum:
        raise ValueError(f"{label} 需要在 1 到 {maximum} 之间")
    return n


def check_config(raw):
    for key, value in raw.items():
        if isinstance(value, dict):
            check_config(value)
        if key in (
            "num_hidden_layers",
            "num_layers",
            "encoder_layers",
            "decoder_layers",
            "n_layer",
            "depth",
        ):
            if value is not None:
                bounded(value, 256, key)
        if key in ("hidden_size", "d_model", "n_embd") and value is not None:
            bounded(value, 65536, key)
        if key in ("num_experts", "num_local_experts") and value is not None:
            bounded(value, 512, key)


def registered_alias(kind, names):
    """Recover a retired class name only with a unique local task match."""
    from transformers.models.auto import modeling_auto

    candidates = set()
    for key, mapping in vars(modeling_auto).items():
        if (
            key.startswith("MODEL_")
            and key.endswith("_MAPPING_NAMES")
            and isinstance(mapping, dict)
        ):
            name = mapping.get(kind)
            if isinstance(name, str):
                candidates.add(name)
    matches = set()
    for requested in names:
        for actual in candidates:
            if actual.casefold() == requested.casefold():
                matches.add(actual)
                continue
            family, sep, task = actual.partition("For")
            if not sep:
                continue
            # Some historical checkpoints used FamilyModel for a single
            # available task, or added a modality before the task name.
            if requested == family + "Model" and len(candidates) == 1:
                matches.add(actual)
            elif (
                requested.startswith(family + "For")
                and requested.endswith(task)
                and requested[len(family) + 3 : -len(task)]
                in ("Visual", "Image", "Text", "Audio")
            ):
                matches.add(actual)
    if len(matches) != 1:
        return None
    cls = getattr(hf, matches.pop(), None)
    if (
        inspect.isclass(cls)
        and issubclass(cls, hf.PreTrainedModel)
        and getattr(cls.config_class, "model_type", None) == kind
    ):
        return cls


class EmptyParameters(TorchDispatchMode):
    """Route legacy uninitialized dense floating allocations to the Meta device."""

    def __init__(self):
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            func is torch.ops.aten.empty.memory_format
            and getattr(kw.get("device"), "type", None) == "cpu"
            and kw.get("layout", torch.strided) == torch.strided
            and not kw.get("pin_memory")
            and getattr(kw.get("dtype"), "is_floating_point", False)
        ):
            kw = dict(kw, device=torch.device("meta"))
            self.count += 1
        return func(*args, **kw)


def instantiate(raw, libraries=()):
    check_config(raw)
    kind = raw.get("model_type")
    names = raw.get("architectures") or []
    if not isinstance(names, list) or any(
        not isinstance(n, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_]+", n)
        for n in names
    ):
        raise ValueError("无效模型类名")
    # Only modules named on the *local* command line can extend the registry.
    providers = [importlib.import_module(name) for name in libraries]
    cls = None
    for lib in providers + [hf]:
        for name in names:
            candidate = getattr(lib, name, None)
            if (
                inspect.isclass(candidate)
                and issubclass(candidate, hf.PreTrainedModel)
                and getattr(candidate.config_class, "model_type", None) == kind
            ):
                cls = candidate
                break
        if cls:
            break
    if not isinstance(kind, str) or not kind:
        raise ValueError("缺少 model_type，无法选择本地实现")
    if names and not cls:
        cls = registered_alias(kind, names)
    if names and not cls:
        raise ValueError(
            f"本机未注册 {names[0]}。请安装可信模型库并用 --library 指定本地模块，或选择静态结构。"
        )
    cfg = (cls.config_class if cls else hf.CONFIG_MAPPING[kind]).from_dict(
        copy.deepcopy(raw)
    )

    def eager(config):
        config._attn_implementation = "eager"
        for value in vars(config).values():
            if isinstance(value, hf.PretrainedConfig):
                eager(value)

    eager(cfg)
    # Resolve lazy Python imports before setting a default device. Library
    # import-time constants need the ambient environment, not Meta storage.
    if cls is None and type(cfg) in hf.AutoModel._model_mapping:
        hf.AutoModel._model_mapping[type(cfg)]
    with torch.device("meta"), EmptyParameters() as empty:
        model = (
            cls(cfg) if cls else hf.AutoModel.from_config(cfg, trust_remote_code=False)
        ).eval()
    if empty.count:
        model._nnde_empty = empty.count
    # Legacy Tensor(n) constructors may ignore the default device. Only
    # discard small locally initialized dense parameters. Preserve parameter aliases.
    real = [(n, p) for n, p in model.named_parameters() if not p.is_meta]
    if real:
        if (
            any(p.device.type != "cpu" or p.layout != torch.strided for _, p in real)
            or sum(p.numel() for _, p in real) > 65536
        ):
            raise ValueError("存在实体参数，停止无权重追踪: " + real[0][0])
        replacements = {
            id(p): torch.nn.Parameter(
                p.detach().to("meta"), requires_grad=p.requires_grad
            )
            for _, p in real
        }
        for module in model.modules():
            for name, p in tuple(
                module.named_parameters(recurse=False, remove_duplicate=False)
            ):
                if id(p) in replacements:
                    setattr(module, name, replacements[id(p)])
        model._nnde_converted = [n for n, _ in real]
        if any(not p.is_meta for p in model.parameters()):
            raise ValueError("存在实体参数，停止无权重追踪")
    if cls and cls.__name__ not in names:
        model._nnde_alias = names[0]
    scope = []
    while type(model).forward is torch.nn.Module.forward:
        children = list(model.named_children())
        if len(children) != 1:
            raise ValueError("模型没有唯一可用的 forward 入口")
        name, model = children[0]
        scope.append(name)
    return model, ".".join(scope)


class Controls(torch.overrides.TorchFunctionMode):
    """Boolean indexing needs concrete mask values. Never materialize activations."""

    def __init__(self):
        self.promotions = set()
        self.concrete_ids = False
        self.scenario = False
        self.indices = {}
        self.escapes = {}

    def keep(self, tensor):
        self.indices[id(tensor)] = tensor
        return tensor

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            self.scenario
            and func is torch.nn.functional.one_hot
            and args
            and args[0].device.type == "cpu"
        ):
            width = kw.get("num_classes", args[1] if len(args) > 1 else -1)
            if width < 0 and args[0].numel():
                width = int(args[0].max()) + 1
            if width * args[0].numel() > IndexPlan.MAX_ELEMENTS:
                raise ValueError("One-hot control budget exceeded")
        if func in (torch.Tensor.tolist, torch.Tensor.item) and args and self.indices:
            # A read via an indexed view can escape the tensor graph too.
            ptr = storage(args[0])
            for key, original in self.indices.items():
                if args[0] is original or (
                    ptr is not None and storage(original) == ptr
                ):
                    self.escapes[key] = func.__name__
        # The tensor overload requires a 0-D fill tensor on the same device.
        # Transfer only this argument. No scalar value is extracted.
        if (
            func in (torch.masked_fill, torch.Tensor.masked_fill)
            and len(args) == 3
            and torch.is_tensor(args[0])
            and args[0].is_meta
            and torch.is_tensor(args[2])
            and args[2].ndim == 0
            and args[2].device.type == "cpu"
        ):
            self.promotions.add(func.__name__)
            args = (*args[:2], args[2].to("meta"))
        # A pointwise kernel with a Meta operand can only return metadata.
        # Convert a temporary argument, never the control itself. Do not
        # touch the one-argument where/nonzero, indexing, or in-place calls.
        if (
            kw.get("out") is None
            and (
                (
                    func in (torch.where, torch.masked_fill, torch.Tensor.masked_fill)
                    and len(args) == 3
                )
                or (
                    func
                    in (
                        torch.nn.functional.conv1d,
                        torch.nn.functional.conv2d,
                        torch.nn.functional.conv3d,
                        torch.nn.functional.linear,
                    )
                    and len(args) > 1
                    and torch.is_tensor(args[1])
                    and args[1].is_meta
                )
                or (
                    func
                    in (
                        torch.add,
                        torch.Tensor.add,
                        torch.Tensor.__add__,
                        torch.Tensor.__radd__,
                        torch.mul,
                        torch.Tensor.mul,
                        torch.Tensor.__mul__,
                        torch.Tensor.__rmul__,
                        torch.div,
                        torch.true_divide,
                        torch.Tensor.div,
                        torch.Tensor.__truediv__,
                    )
                    and len(args) == 2
                )
            )
            and any(torch.is_tensor(x) and x.is_meta for x in args)
        ):
            if any(
                torch.is_tensor(x) and x.device.type == "cpu" and x.ndim > 0
                for x in args
            ):
                self.promotions.add(func.__name__)
                # Keep dispatch on this stack. A generator frame here
                # would detach each transfer from its originating call.
                promoted = list(args)
                for index, x in enumerate(args):
                    if torch.is_tensor(x) and x.device.type == "cpu" and x.ndim > 0:
                        promoted[index] = x.to("meta")
                args = tuple(promoted)
        # Lengths and batch indices are concrete control data. Keep only
        # these known inputs on CPU through an explicit device transfer.
        if (
            func is torch.Tensor.to
            and args
            and (
                id(args[0]) in self.indices
                or (
                    self.indices
                    and args[0].device.type == "cpu"
                    and args[0].dtype == torch.bool
                )
            )
        ):
            target = kw.get("device", args[1] if len(args) > 1 else None)
            if str(target) == "meta":
                if "device" in kw:
                    kw = dict(kw, device="cpu")
                else:
                    args = (args[0], "cpu", *args[2:])
        if (
            func in (torch.zeros, torch.ones, torch.full)
            and str(kw.get("device")) == "meta"
            and kw.get("dtype") == torch.bool
        ):
            kw = dict(kw, device="cpu")
        return func(*args, **kw)


def _time_major_features(forward, key):
    """Return true only for explicit batch, time, features unpacking."""
    import ast
    import textwrap

    try:
        source = inspect.getsource(inspect.unwrap(forward))
        tree = ast.parse(textwrap.dedent(source))
    except (OSError, TypeError, SyntaxError, ValueError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    for node in tree.body[0].body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target, rhs = node.targets[0], node.value
        if isinstance(target, ast.Name) and target.id == key:
            return False
        if not (
            isinstance(rhs, ast.Attribute)
            and rhs.attr == "shape"
            and isinstance(rhs.value, ast.Name)
            and rhs.value.id == key
        ):
            continue
        if not (isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 3):
            continue
        names = [n.id.lower() if isinstance(n, ast.Name) else "" for n in target.elts]
        return (
            names[0] in {"b", "batch", "bsz", "batch_size"}
            and names[1]
            in {
                "time",
                "time_steps",
                "timesteps",
                "frames",
                "num_frames",
                "sequence_length",
                "seq_length",
                "seq_len",
            }
            and names[2]
            in {
                "_",
                "features",
                "num_features",
                "feature_dim",
                "mel_bins",
                "num_mel_bins",
                "feature_size",
            }
        )
    return False


def plan(model, tokens=16, frames=None, valid=None, controls=None, preprocessor=None):
    """Infer common tensor contracts from forward signature and nested configs."""
    bounded(tokens, 2048, "tokens")
    cfg = model.config
    params = inspect.signature(model.forward).parameters
    audio = getattr(cfg, "audio_config", None) or cfg
    vision = (
        getattr(cfg, "vision_config", None)
        or getattr(cfg, "backbone_config", None)
        or cfg
    )
    text = getattr(cfg, "text_config", None) or cfg
    kw = {}
    length_field = None
    notes = []
    if getattr(model, "_nnde_alias", None):
        notes.append(f"本地任务注册表匹配 {model._nnde_alias} → {type(model).__name__}")
    if getattr(model, "_nnde_empty", 0):
        notes.append(f"未初始化浮点分配直接放到 Meta · {model._nnde_empty}")
    if getattr(model, "_nnde_converted", None):
        notes.append("小型初始化参数已转至 Meta · " + ", ".join(model._nnde_converted))

    def tensor(*shape):
        return torch.zeros(*shape, device="meta", dtype=model.dtype)

    def sequence(length):
        vocab = bounded(
            getattr(text, "vocab_size", None) or 32000, 2000000, "vocab_size"
        )
        return [i % vocab for i in range(1, length + 1)]

    if "input_ids" in params:
        limit = getattr(text, "max_position_embeddings", None)
        if limit and tokens > limit:
            raise ValueError(f"文本长度超过 {limit}")
        kw["input_ids"] = torch.tensor([sequence(tokens)])
    if "pixel_values" in params:
        size = getattr(vision, "image_size", None) or getattr(cfg, "image_size", None)
        if size is None and isinstance(preprocessor, dict):
            size = (
                preprocessor.get("crop_size")
                if preprocessor.get("do_center_crop")
                else None
            ) or preprocessor.get("size")
            if size:
                notes.append("图像尺寸来自预处理配置")
        if size is None:
            missing = MissingImageSize if preprocessor is None else UnsupportedInputs
            raise missing("缺少图像尺寸，请检查 image_size 或预处理配置")
        if isinstance(size, dict):
            if "shortest_edge" in size and not ("height" in size or "width" in size):
                size = size["shortest_edge"]
                notes.append("按最短边构造正方形样本")
            else:
                size = (size.get("height"), size.get("width"))
        if isinstance(size, (tuple, list)) and len(size) != 2:
            raise UnsupportedInputs("图像需要高和宽两个维度")
        h, w = size if isinstance(size, (tuple, list)) else (size, size)
        if h is None or w is None:
            raise UnsupportedInputs("预处理配置缺少图像高宽")
        dims = (
            bounded(getattr(vision, "num_channels", 3), 16, "channels"),
            bounded(h, 4096, "height"),
            bounded(w, 4096, "width"),
        )
        # Only infer a temporal axis with an explicit clip contract.
        clip = getattr(vision, "num_frames", None)
        if clip and any(isinstance(m, torch.nn.Conv3d) for m in model.modules()):
            dims = (bounded(clip, 1024, "num_frames"), *dims)
            notes.append("按帧数与三维卷积构造视频输入 B×T×C×H×W")
        kw["pixel_values"] = tensor(1, *dims)
        if "pixel_mask" in params:
            h, w = kw["pixel_values"].shape[-2:]
            kw["pixel_mask"] = torch.ones(1, h, w, dtype=torch.long)
            if controls:
                controls.keep(kw["pixel_mask"])
            if "input_ids" in kw and "attention_mask" in params:
                kw["attention_mask"] = torch.ones_like(kw["input_ids"])
    if "input_features" in params or "input_values" in params:
        spec = "input_features" in params
        feature_fn = getattr(model, "get_audio_features", None)
        fields = set(params)
        if feature_fn:
            fields.update(inspect.signature(feature_fn).parameters)
        # A signature advertises the contract. Accept unambiguous length
        # fields only and report unit assumptions for review in the viewer.
        choices = sorted(
            k
            for k in fields
            if re.fullmatch(r"(?:audio_)?(?:feature|input)_lengths", k)
        )
        length_field = next(
            (k for k in choices if k.startswith("audio_")), None
        ) or next(iter(choices), None)
        fixed = None
        stride = 1
        if spec and (getattr(cfg, "is_encoder_decoder", False) or length_field):
            convs = [
                m.stride[0] for m in model.modules() if isinstance(m, torch.nn.Conv1d)
            ]
            stride = math.prod(convs)
            window = getattr(audio, "max_source_positions", None)
            if window:
                fixed = window * stride
        length = bounded(
            frames if frames is not None else fixed or (198 if spec else 16000),
            65536,
            "frames",
        )
        if fixed and length != fixed:
            raise ValueError(f"该编码器要求 {fixed} 帧，请清空帧数或输入 {fixed}")
        valid = bounded(valid if valid is not None else length, length, "有效长度")
        key = "input_features" if spec else "input_values"
        kw[key] = (
            tensor(
                1,
                bounded(
                    getattr(audio, "num_mel_bins", None)
                    or getattr(audio, "feature_size", None)
                    or getattr(audio, "input_feat_per_channel", None),
                    2048,
                    "mel bins",
                ),
                length,
            )
            if spec
            else tensor(1, length)
        )
        if spec and not fixed:
            # A front-end feature axis may be specified as bins × stacked channels.
            width = getattr(audio, "input_feat_per_channel", None)
            if width:
                width = bounded(width, 2048, "feature bins") * bounded(
                    getattr(audio, "input_channels", 1), 16, "input_channels"
                )
                kw[key] = tensor(1, length, width)
                notes.append("按每通道特征数构造 B×T×F")
        if (
            spec
            and not getattr(audio, "input_feat_per_channel", None)
            and _time_major_features(model.forward, key)
        ):
            kw[key] = kw[key].transpose(1, 2).contiguous()
            notes.append("根据 forward 直接解包的输入形状构造 B×T×F")
        mask = (
            "feature_attention_mask"
            if "feature_attention_mask" in params
            else "attention_mask"
        )
        if length_field:
            merge = bounded(getattr(cfg, "audio_merge_size", 1), 65536, "merge")
            unit = (
                stride * merge
                if length_field.startswith("audio_") and feature_fn
                else 1
            )
            size = (valid + unit - 1) // unit
            keep = controls.keep if controls else lambda x: x
            kw[length_field] = keep(torch.tensor([size], dtype=torch.long))
            notes.append(f"{length_field} = {size} · stride {stride} × merge {merge}")
            for field in sorted(fields):
                if re.fullmatch(r"(?:audio_)?chunk_mapping", field):
                    kw[field] = keep(torch.zeros(1, dtype=torch.long))
        if mask in params and (
            mask == "feature_attention_mask"
            or (valid < length and not length_field and "input_ids" not in kw)
        ):
            kw[mask] = (torch.arange(length)[None, :] < valid).long()
        elif valid != length and not length_field:
            raise ValueError("该入口不接受有效长度掩码")
        notes.append(f"音频有效长度 {valid} / {length}")
    elif frames is not None or valid is not None:
        raise ValueError("该入口没有音频特征，请清空音频长度")
    if "input_ids" in kw:
        for modality, key in [("audio", "input_features"), ("image", "pixel_values")]:
            marker = getattr(cfg, modality + "_token_id", None)
            if marker is None:
                marker = getattr(cfg, modality + "_token_index", None)
            if marker is None or key not in kw:
                continue
            # Measure projected features using the model's own exposed method.
            fn = getattr(model, "get_" + modality + "_features", None)
            if not fn:
                raise UnsupportedInputs(f"无法确定 {modality} 占位符数量")
            args = {
                n: v for n, v in kw.items() if n in inspect.signature(fn).parameters
            }
            try:
                features = fn(**args)
            except ValueError as error:
                # Exceptions inside the optional projection probe describe
                # unsupported input contracts, not invalid user options.
                if (
                    modality != "image"
                    or kw[key].ndim != 4
                    or "expected 5, got 4" not in str(error)
                    or kw[key].numel() > 4_000_000
                ):
                    raise UnsupportedInputs(str(error)) from error
                # Multi-image encoders may inspect pixels to remove padding.
                # Probe one concrete, non-padding image. Never materialize weights.
                args[key] = kw[key] = torch.ones(
                    (1, *kw[key].shape), dtype=kw[key].dtype, device="cpu"
                )
                notes.append("单图多图像轴 · 合成非填充输入")
                try:
                    features = fn(**args)
                except ValueError as retry:
                    raise UnsupportedInputs(str(retry)) from retry
            if isinstance(features, dict):
                projected = features.get("pooler_output")
                if projected is not None:
                    features = projected
            if isinstance(features, (list, tuple)) and len(features) == 1:
                features = features[0]
            if not torch.is_tensor(features) or features.ndim not in (2, 3):
                raise UnsupportedInputs(f"{modality} 未返回单个序列")
            n = bounded(features.shape[-2], 65536, "占位符")
            start, end = [
                getattr(cfg, modality + "_" + side + "_token_id", None)
                for side in ("start", "end")
            ]
            ids = kw["input_ids"][0].tolist()
            ids = (
                ids[:2]
                + ([] if start is None else [start])
                + [marker] * n
                + ([] if end is None else [end])
                + ids[2:]
            )
            if limit and len(ids) > limit:
                raise ValueError(f"文本长度超过 {limit}")
            kw["input_ids"] = torch.tensor([ids])
            if controls and (modality == "image" or length_field):
                controls.keep(kw["input_ids"])
            if modality == "audio" and length_field and "attention_mask" in params:
                kw["attention_mask"] = torch.ones_like(kw["input_ids"], device="meta")
            notes.append(f"{modality} 投影实测 {n} 个占位符")
    if (
        "input_ids" in kw
        and "attention_mask" in kw
        and kw["attention_mask"].shape != kw["input_ids"].shape
    ):
        kw["attention_mask"] = torch.ones_like(kw["input_ids"])
    if getattr(cfg, "is_encoder_decoder", False) and "decoder_input_ids" in params:
        kw["decoder_input_ids"] = torch.tensor(
            [[getattr(cfg, "decoder_start_token_id", 0) or 0] + sequence(tokens - 1)]
        )
    if set(kw) == {"input_ids"}:
        if controls and controls.concrete_ids:
            controls.keep(kw["input_ids"])
        else:
            kw["input_ids"] = kw["input_ids"].to("meta")
        if (
            getattr(text, "pad_token_id", None) is not None
            and "attention_mask" in params
        ):
            kw["attention_mask"] = torch.ones_like(kw["input_ids"])
    if "use_cache" in params:
        kw["use_cache"] = False
    missing = [
        k
        for k, p in params.items()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.default == p.empty
        and k not in kw
    ]
    if missing or not any(torch.is_tensor(v) for v in kw.values()):
        raise UnsupportedInputs("无法自动构造输入 " + ", ".join(missing or params))
    # Bind by signature so input rows follow forward port order.
    return {k: kw[k] for k in params if k in kw}, notes


def shapes(value):
    return [list(t.shape) for t in tree_leaves(value) if torch.is_tensor(t)]


def record(model, kw, *, allow_partial=False, index_plan=None):
    rows = []
    limit = (
        200000
        if index_plan and (index_plan.scenario != "strict" or index_plan.decisions)
        else 100000
    )
    registered_count = sum(1 for _ in model.named_modules())

    def hook(name):
        def save(mod, args, kwargs, out):
            rows.append(
                dict(
                    path=name,
                    kind=type(mod).__name__,
                    inputs=shapes((args, kwargs)),
                    outputs=shapes(out),
                )
            )

        return save

    with ExitStack() as stack:
        for name, m in model.named_modules():
            stack.enter_context(m.register_forward_hook(hook(name), with_kwargs=True))
        output, d = capture(
            model,
            kwargs=kw,
            side=0,
            allow_partial=allow_partial,
            retain_failure=allow_partial,
            index_plan=index_plan,
            limit=limit,
            root=Path(inspect.getfile(type(model))).parent,
        )
    d["registeredCount"] = registered_count
    for external in d["modules"][registered_count:]:
        external["runtimeOnly"] = True
    if "event limit reached" in d["warnings"]:
        if allow_partial:
            return (
                registered_structure(
                    model, ValueError(f"超过 {limit} 个事件，丢弃截断记录")
                ),
                [],
            )
        raise ValueError(f"超过 {limit} 个事件，未生成不完整的图")
    if allow_partial and d.get("failure") and not d["events"]:
        d.update(registrationOnly=True, calls=[], results=[])
        return d, []
    if (
        not d.get("blocked")
        and not d.get("failure")
        and (not d["results"] or None in d["results"])
    ):
        if allow_partial:
            d.update(failure="未捕获全部返回值", results=[])
            output = None
        else:
            raise ValueError("未捕获全部返回值")
    index = 0
    for name, t in kw.items():
        if not torch.is_tensor(t):
            continue
        d["events"][index]["op"] = name
        d["names"][f"{index}:0"] = name
        index += 1
    if isinstance(output, dict):
        keys = iter(d["results"])
        for name, value in output.items():
            for i, _ in enumerate(leaves(value)):
                d["names"][next(keys)] = name + (f".{i}" if i else "")
    active = {e["call"] for e in d["events"]}
    remap = {-1: -1}
    calls = []
    for i, c in enumerate(d["calls"]):
        c["parent"] = remap[c["parent"]]
        if c["name"] == "wrapper" and i not in active:
            remap[i] = c["parent"]
        else:
            remap[i] = len(calls)
            calls.append(c)
    d["calls"] = calls
    for e in d["events"]:
        e["call"] = remap[e["call"]]
    if index_plan and (index_plan.scenario != "strict" or index_plan.decisions):
        d["forward"] = dict(
            scenario=index_plan.scenario,
            assumptions=index_plan.choices,
            decisionsUsed=index_plan.used,
            decisionsProvided=len(index_plan.decisions),
        )
    validate(d)
    return d, rows


def forward(raw, title, libraries=(), *, auto_controls=True, symbolic=True, **options):
    """Retry only shape-independent synthetic text controls on a fresh model."""
    first = _attempt(
        raw, title, libraries, False, options, symbolic=symbolic and auto_controls
    )
    stop = first.get("blocked", {})
    inputs = first["forward"]["inputs"]
    if (
        not auto_controls
        or stop.get("op")
        not in ("_local_scalar_dense", "nonzero", "_to_copy", "index.Tensor")
        or any(
            e["op"] in ("topk", "argmax", "max.dim") and not e.get("control")
            for e in first["events"]
        )
        or first["forward"].get("assumptions")
        or stop.get("reason") != "value"
        or "input_ids" not in inputs
        or set(inputs) - {"input_ids", "attention_mask", "decoder_input_ids"}
    ):
        return first
    started = time.perf_counter()
    try:
        retry = _attempt(raw, title, libraries, True, options, symbolic=symbolic)
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError):
        retry = None
    success = retry is not None and retry["forward"]["complete"]
    result = retry if success else first
    meta = result["forward"]
    meta["seconds"] = first["forward"]["seconds"] + round(
        time.perf_counter() - started, 3
    )
    meta["controlRetry"] = {
        "accepted": success,
        "initialStop": stop,
        "originalInputs": inputs,
    }
    meta["notes"].append(
        "显式合成控制输入重试成功，原路径需要控制数据"
        if success
        else "控制输入重试未完成，保留原始停止点"
    )
    return result


def _attempt(raw, title, libraries, explicit, options, symbolic=True):
    started = time.perf_counter()
    torch.set_num_threads(2)
    options = dict(options)
    policy = IndexPlan(options.pop("scenario", "strict"), options.pop("decisions", ""))
    explore = policy.scenario != "strict" or bool(policy.decisions)
    model, scope = instantiate(raw, libraries)
    original = torch.autocast

    def autocast(device_type, *args, **kwargs):
        if device_type == "meta" and kwargs.get("enabled") is False:
            return nullcontext()
        return original(device_type, *args, **kwargs)

    with torch.no_grad(), Controls() as controls, patch.object(
        torch, "autocast", autocast
    ):
        kw, notes, rows = {}, [], []
        try:
            controls.concrete_ids = explicit
            controls.scenario = explore
            kw, notes = plan(model, controls=controls, **options)
            if explicit:
                shape = kw["input_ids"].shape
                params = inspect.signature(model.forward).parameters
                supplied = ["input_ids"] if kw["input_ids"].device.type == "cpu" else []
                for name in ("attention_mask", "position_ids"):
                    if name in params:
                        v = (
                            torch.ones(shape, dtype=torch.long)
                            if name == "attention_mask"
                            else torch.arange(shape[-1])[None, :]
                        )
                        kw[name] = controls.keep(v)
                        supplied.append(name)
                if not supplied:
                    raise UnsupportedInputs("无可复现的控制输入")
                notes.append("CPU 合成控制输入 · " + ", ".join(supplied))
                kw = {name: kw[name] for name in params if name in kw}
        except (
            UnsupportedInputs,
            RuntimeError,
            TypeError,
            IndexError,
            AttributeError,
            KeyError,
        ) as error:
            d = registered_structure(model, error)
        else:
            controls.escapes.clear()
            d, rows = record(
                model,
                kw,
                allow_partial=True,
                **({"index_plan": policy} if explore or symbolic else {}),
            )
        for i, (name, t) in enumerate(
            (k, v) for k, v in kw.items() if torch.is_tensor(v)
        ):
            if not d.get("registrationOnly") and id(t) in controls.escapes:
                d["events"][i]["controlRead"] = controls.escapes[id(t)]
    if controls.promotions:
        notes.append(
            "混合设备逐元素操作使用临时 Meta 形状副本 · "
            + ", ".join(sorted(controls.promotions))
        )
    d["sourceKind"] = "meta"
    d["name"] = title
    cut = d.get("blocked")
    failure = d.get("failure")
    if cut:
        reason = "需要实际数据" if cut["reason"] == "value" else "算子执行失败"
        d["warnings"].append(
            f"部分追踪 · {cut['op']} {reason}，已停在 #{cut['event']}。无模型输出。"
        )
    if failure:
        d["warnings"].append("前向未完成 · " + failure)
    d["engine"] = (
        "Meta · 仅注册结构"
        if d.get("registrationOnly")
        else "Meta · 部分追踪" if cut or failure else "Forward · Meta"
    )
    d["forward"] = dict(
        **d.get("forward", {}),
        complete=not (cut or failure),
        scope=scope,
        model=type(model).__name__,
        rows=rows,
        notes=notes,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=round(time.perf_counter() - started, 3),
        torch=str(torch.__version__),
        transformers=hf.__version__,
        inputs={k: list(t.shape) for k, t in kw.items() if torch.is_tensor(t)},
    )
    if explore and not d.get("registrationOnly"):
        f = d["forward"]
        if policy.choices:
            d["engine"] = "条件模拟 · Meta" + ("" if f["complete"] else " · 部分追踪")
            d["warnings"].insert(
                0, "条件模拟 · 路由或布尔选择为显式假设，不能代表实际模型的分支。"
            )
        if policy.used < len(policy.decisions):
            notes.append(f"未使用 {len(policy.decisions)-policy.used} 个布尔选择")
    d["warnings"].append("合成输入 · 无权重前向，仅记录本次路径与形状，无激活值。")
    return d
