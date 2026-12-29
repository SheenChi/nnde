"""Optional captions for the packaged examples. Not imported by NNDE."""

import argparse
import json
from pathlib import Path


def describe(which, data):
    """Optional example captions. Capture and graph layout do not need these."""
    data["shortName"] = {
        "cam": "CAM++",
        "ecapa": "ECAPA-TDNN",
        "whisper": "Whisper Tiny",
    }[which]
    data["description"] = {
        "cam": "中英双语声纹模型。2 秒合成音频转为 198 帧滤波器组特征，经过卷积前端与三组密集时延层，再池化成 192 维声纹向量。",
        "ecapa": "VoxCeleb 声纹模型。2 秒合成音频转为 201 帧特征。三个 SE-Res2Net 块的输出按通道拼接，再经过注意力统计池化，得到 192 维声纹向量。",
        "whisper": "多语种 Tiny。2 秒合成音频补齐到 30 秒后提取频谱。解码器同时接收音频表示和 4 个中文转写提示词元。这里展示单次前向的词表分数，未循环生成文本。",
    }[which]
    names = {
        "cam": {
            "head": "卷积前端 · FCM",
            "xvector": "时延网络与声纹提取",
            "xvector.tdnn": "时延卷积 · TDNN",
            "xvector.out_nonlinear": "归一化与激活",
            "xvector.stats": "统计池化",
            "xvector.dense": "声纹投影",
            **{f"xvector.transit{i}": f"通道压缩 {i}" for i in (1, 2, 3)},
        },
        "ecapa": {
            "blocks.0": "时延卷积 · TDNN",
            "mfa": "多层特征聚合",
            "asp": "注意力统计池化",
            "asp_bn": "批归一化",
            "fc": "声纹投影",
        },
        "whisper": {
            "encoder": "音频编码器",
            "decoder": "文本解码器",
            "encoder.conv1": "一维卷积",
            "encoder.conv2": "步长为 2 的卷积",
            "encoder.ln_post": "层归一化",
            "decoder.token_embedding": "词元嵌入",
            "decoder.ln": "层归一化",
        },
    }[which]
    modules = data["modules"]
    calls = data["calls"]
    spans = {}
    for i, e in enumerate(data["events"]):
        j = e["call"]
        while j >= 0:
            spans.setdefault(j, [i, i])[1] = i
            j = calls[j]["parent"]
    notes = data["notes"] = {}
    for j, (a, b) in spans.items():
        c = calls[j]
        if c.get("method") != "forward":
            continue
        path = modules[c["module"]]["path"]
        title = names.get(path)
        if c["name"] == "CAMDenseTDNNBlock":
            depth = sum(1 for m in modules if m["parent"] == c["module"])
            title = f"CAM 密集块 × {depth}"
        if c["name"] == "MultiHeadAttention":
            title = "交叉注意力" if path.endswith(".cross_attn") else "自注意力"
        if title:
            notes[f"{a}-{b}"] = {"label": title}
    if which == "whisper":
        notes["0-0"] = {"label": "对数梅尔频谱"}
        notes["1-1"] = {
            "label": "解码提示词元",
            "text": "依次指定转写起始、中文、转写任务和不输出时间戳。",
        }
    else:
        notes["0-0"] = {"label": "滤波器组特征"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["cam", "ecapa", "whisper"])
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.trace.read_text(encoding="utf-8"))
    describe(args.model, data)
    args.output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
