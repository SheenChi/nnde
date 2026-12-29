"""Record three unmodified pretrained speech networks from local weights."""

import argparse
import json
from pathlib import Path

import torch

from nnde import validate
from nnde.trace import capture


def example(which, weights):
    # Identical deterministic two-second test signal for the three front ends.
    t = torch.arange(32000, dtype=torch.float32) / 16000
    wav = 0.13 * torch.sin(2 * torch.pi * (160 * t + 90 * t.square()))
    wav += 0.02 * torch.randn(t.shape, generator=torch.Generator().manual_seed(43))
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if which == "cam":
        from funasr.models.campplus.model import CAMPPlus
        from torchaudio.compliance.kaldi import fbank

        model = CAMPPlus(feat_dim=80, embedding_size=192)
        features = fbank(wav[None], num_mel_bins=80, sample_frequency=16000)
        args = ((features - features.mean(dim=0))[None],)
        name = "CAM++ · 中英双语"
    elif which == "ecapa":
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

        model = ECAPA_TDNN(
            input_size=80, channels=[1024, 1024, 1024, 1024, 3072], lin_neurons=192
        )
        features = Fbank(n_mels=80)(wav[None])
        args = (features - features.mean(dim=1, keepdim=True),)
        name = "ECAPA-TDNN · VoxCeleb"
    else:
        import whisper
        from whisper.model import ModelDimensions, Whisper
        from whisper.tokenizer import get_tokenizer

        model = Whisper(ModelDimensions(**checkpoint["dims"]))
        checkpoint = checkpoint["model_state_dict"]
        tokenizer = get_tokenizer(multilingual=True, language="zh", task="transcribe")
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(wav))
        tokens = torch.tensor([tokenizer.sot_sequence_including_notimestamps])
        args = (mel[None], tokens)
        name = "Whisper Tiny · 多语种"
    model.load_state_dict(checkpoint, strict=True)
    return name, model.eval(), args


@torch.inference_mode()
def record(which, weights, output):
    torch.set_num_threads(4)
    name, model, args = example(which, weights)
    reference = model(*args)
    actual, data = capture(model, args, side=6)
    torch.testing.assert_close(actual, reference)
    assert torch.isfinite(actual).all() and not data["warnings"]
    data["name"] = name
    validate(data)
    print(
        name,
        [list(x.shape) for x in args],
        "->",
        list(actual.shape),
        len(data["events"]),
        "events",
        len(data["modules"]),
        "modules",
    )
    output.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["cam", "ecapa", "whisper"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    record(options.model, options.checkpoint, options.output)
