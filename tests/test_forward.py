import importlib.util
import unittest
from unittest.mock import patch

from nnde.service import repository


class Sources(unittest.TestCase):
    def test_repositories(self):
        self.assertEqual(
            repository("https://huggingface.co/a/b/tree/v3"), ("a/b", "v3")
        )
        for value in (
            "../a",
            "x/../y",
            "http://127.0.0.1/a",
            "a/b/model.py",
            "user/model?foo=42",
            "https://huggingface.co/a/b/resolve/main/weights.bin",
        ):
            with self.assertRaises(ValueError):
                repository(value)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install .[forward]")
class ConfigOnly(unittest.TestCase):
    def collect(self, kind, architecture, **config):
        from nnde.forward import forward

        with patch(
            "transformers.PreTrainedModel.from_pretrained", side_effect=AssertionError
        ), patch("socket.socket.connect", side_effect=AssertionError):
            return forward(
                dict(model_type=kind, architectures=[architecture], **config),
                "local",
                tokens=5,
            )

    def test_text(self):
        d = self.collect(
            "bert",
            "BertForMaskedLM",
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            num_hidden_layers=2,
            vocab_size=99,
        )
        f = d["forward"]
        self.assertEqual(f["rows"][-1]["outputs"], [[1, 5, 99]])
        self.assertTrue(
            all(
                t["device"] == "meta"
                for m in d["modules"]
                for t in m["tensors"]
                if not t["buffer"]
            )
        )
        self.assertEqual(set(f["inputs"]), {"input_ids", "attention_mask"})
        self.assertFalse(any("sample" in t for e in d["events"] for t in e["outputs"]))

    def test_vision(self):
        f = self.collect(
            "vit",
            "ViTForImageClassification",
            num_channels=1,
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            num_hidden_layers=2,
            image_size=64,
            patch_size=8,
        )["forward"]
        self.assertEqual(f["inputs"], {"pixel_values": [1, 1, 64, 64]})

    def test_audio(self):
        f = self.collect(
            "whisper",
            "WhisperForConditionalGeneration",
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            d_model=16,
            num_mel_bins=32,
            max_source_positions=37,
        )["forward"]
        self.assertEqual(
            f["inputs"], dict(input_features=[1, 32, 74], decoder_input_ids=[1, 5])
        )

    def test_multiple_modalities(self):
        config = dict(
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            num_hidden_layers=1,
        )
        f = self.collect(
            "clip",
            "CLIPModel",
            vision_config=dict(config, image_size=32, patch_size=8),
            text_config=config,
            projection_dim=16,
        )["forward"]
        self.assertEqual(
            f["inputs"], dict(input_ids=[1, 5], pixel_values=[1, 3, 32, 32])
        )

    def test_unregistered_fails_closed(self):
        with self.assertRaises(ValueError):
            self.collect(
                "mystery", "MyUnknownModel", auto_map={"AutoModel": "files.Untrusted"}
            )

    def test_mask_and_audio_tokens_by_probe(self):
        import torch
        from types import SimpleNamespace
        from nnde.forward import plan

        class Pair:
            dtype = torch.float32
            config = SimpleNamespace(
                audio_token_id=155, num_mel_bins=40, vocab_size=200
            )

            def forward(self, input_ids, input_features, feature_attention_mask):
                pass

            def get_audio_features(self, input_features, feature_attention_mask):
                return torch.empty(
                    int(feature_attention_mask.sum()) // 5, 32, device="meta"
                )

        kw, _ = plan(Pair(), frames=45, valid=30, tokens=5)
        self.assertEqual(tuple(kw["input_ids"].shape), (1, 11))
        self.assertEqual(int((kw["input_ids"] == 155).sum()), 6)
        with self.assertRaises(ValueError):
            plan(Pair(), frames=45, valid=46)

    def test_storage_identity(self):
        import torch
        from nnde.trace import storage

        a, b = torch.empty(3, device="meta"), torch.empty(3, device="meta")
        self.assertIsNotNone(storage(a))
        self.assertEqual(storage(a), storage(a[:2]))
        self.assertNotEqual(storage(a), storage(b))
