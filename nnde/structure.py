"""Snapshot a registered nn.Module hierarchy without retaining tensors."""

from __future__ import annotations

import math
import weakref

import torch


def configuration(m):
    # Read plain attributes only. Avoid calling user reprs and property getters.
    props = {}
    fields = (
        "in_features out_features in_channels out_channels kernel_size stride padding "
        "dilation groups padding_mode output_padding normalized_shape num_features "
        "eps elementwise_affine affine track_running_stats p inplace dim num_embeddings "
        "embedding_dim padding_idx hidden_size input_size num_layers bidirectional "
        "batch_first proj_size num_heads n_heads nhead head_dim d_model hidden_dim "
        "embed_dim kdim vdim norm_first dropout expansion scale_factor output_size "
    )
    for key in fields.split():
        value = vars(m).get(key)
        if type(value) in (int, bool) or (
            type(value) is float and math.isfinite(value)
        ):
            props[key] = value
        elif type(value) in (list, tuple, torch.Size) and all(
            type(x) is int for x in value
        ):
            props[key] = list(value)
        elif key in ("padding_mode", "padding") and type(value) is str:
            props[key] = value
    if "bias" in m._parameters:
        props["bias"] = m._parameters["bias"] is not None
    return props


class Structure:
    def __init__(self, data):
        self.modules = data["modules"] = []
        self.ids = {}
        self.tensor_ids = {}
        self.next_id = 0

    def entry(self, obj, store):
        hit = store.get(id(obj))
        if hit and hit[0]() is obj:
            return hit[1]

    def tensor(self, key, t, buffer):
        uid = self.entry(t, self.tensor_ids)
        if uid is None:
            uid = self.next_id
            self.next_id += 1
            self.tensor_ids[id(t)] = (weakref.ref(t), uid)
        try:
            shape = list(t.shape)
        except (ValueError, RuntimeError):
            shape = None
        return {
            "id": uid,
            "name": key,
            "shape": shape,
            "dtype": str(t.dtype).removeprefix("torch."),
            "device": str(t.device),
            "buffer": buffer,
            "grad": t.requires_grad,
        }

    def record(self, root, names, params):
        indices = {}
        for path, m in root.named_modules():
            parent, _, name = path.rpartition(".")
            mid = self.entry(m, self.ids)
            if mid is None:
                mid = len(self.modules)
                self.ids[id(m)] = (weakref.ref(m), mid)
                self.modules.append(
                    {
                        "type": type(m).__name__,
                        "config": configuration(m),
                        "tensors": [],
                        "aliases": [],
                    }
                )
            indices[path] = mid
            node = self.modules[mid]
            node.update(parent=indices[parent] if path else -1, name=name, path=path)
            names[id(m)] = (weakref.ref(m), path, mid)
            node["tensors"] = []
            for buf, entries in [(False, m._parameters), (True, m._buffers)]:
                for key, t in entries.items():
                    if t is None:
                        continue
                    params[id(t)] = (weakref.ref(t), (path + "." if path else "") + key)
                    node["tensors"].append(self.tensor(key, t, buf))
        for path, m in root.named_modules():
            for name, child in m._modules.items():
                target = self.entry(child, self.ids)
                alias = (path + "." if path else "") + name
                if target is not None and alias not in indices:
                    aliases = self.modules[target]["aliases"]
                    if alias not in aliases:
                        aliases.append(alias)

    def register(self, m, names, params, frames):
        if self.entry(m, self.ids) is not None:
            return
        # Some projects only call an inner module, e.g. model.encoder(x).
        for fr, owner in frames:
            if owner is not None:
                continue
            for obj in tuple(fr.f_locals.values()):
                if (
                    isinstance(obj, torch.nn.Module)
                    and obj is not m
                    and self.entry(obj, self.ids) is None
                    and "_modules" in vars(obj)
                    and any(child is m for child in obj.modules())
                ):
                    self.record(obj, names, params)
                    return
        self.record(m, names, params)
