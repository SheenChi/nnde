"""Structural guardrails. Specific identities belong only to test data and demos."""

import re
import unittest
from pathlib import Path
from nnde import validate

ROOT = Path(__file__).parents[1] / "nnde"


class Isolation(unittest.TestCase):
    def test_runtime_does_not_recognize_the_benchmark(self):
        # Smoke check in addition to behavioural rename tests. The vocabulary
        # is not a definition of model neutrality.
        forbidden = re.compile(
            r"birefnet|swinir|sgmse|cnn8rnn|mpse-smoe|train_distillation|tinyasr|diarizen|zipformer|but-fit|telegrammessenger|phimoe|deepseek|granitemoe|switch_transformers|xlm.roberta|wav2vec2|nemotron|spkcache|camplus|ecapa|whisper|qwen|moss_transcribe|llama|segformer|smolvlm|mask2former|jetmoe|regnet_x|efficientnet|shufflenet|mnasnet|convnext|alexnet|densenet|squeezenet|electra-small|flan-t5|data2vec|opt-125m|keypoint_decoder|metric_head|time_merge|apply_chunking_to_forward|tests/baselines",
            re.I,
        )
        for p in ROOT.rglob("*"):
            if p.suffix not in (".py", ".js", ".html") or p.name.endswith(".min.js"):
                continue
            self.assertIsNone(forbidden.search(p.read_text()), str(p))

    def test_core_has_no_semantic_vocabulary(self):
        source = (ROOT / "web" / "ir.js").read_text()
        self.assertNotRegex(
            source,
            r"(?i)lm_head|attn|mlp|conv2d|embed_tokens|model_type|architectures|query_proj|audio_|vision_|\.path\.includes",
        )

    def test_invalid_records(self):
        valid = dict(
            version=2,
            events=[dict(call=-1, inputs=[], outputs=[{}])],
            calls=[],
            modules=[dict(parent=-1)],
            results=["0:0"],
        )
        validate(valid)
        for patch in (
            dict(modules=[dict(parent=1), dict(parent=0)]),
            dict(moduleReturns=[1]),
            dict(results=["9:0"]),
            dict(failure="cut"),
            dict(blocked=dict(event=0)),
            dict(calls=[dict(parent=-1, module=2)]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate(dict(valid, **patch))
