import unittest, io, torch, zipfile
from collections import OrderedDict
from unittest.mock import patch
from nnde.catalog import zip_manifest, catalog, state_dict


class Catalog(unittest.TestCase):
    def test_directory(self):
        data = io.BytesIO()
        torch.save(
            OrderedDict(
                [
                    ("random.0.table", torch.zeros(120, 240)),
                    ("other.bias", torch.zeros(3, dtype=torch.int64)),
                ]
            ),
            data,
        )
        contents = data.getvalue()
        accesses = []

        def read(start, n):
            accesses.append((start, n))
            return contents[start : start + n]

        w = zip_manifest(read, len(contents))
        self.assertEqual(w["random.0.table"]["shape"], (120, 240))
        self.assertEqual(w["other.bias"]["dtype"], "I64")
        self.assertLess(sum(n for _, n in accesses), len(contents) // 10)
        for e in zipfile.ZipFile(data).infolist():
            if "/data/" in e.filename:
                self.assertTrue(
                    all(
                        start + n <= e.header_offset
                        or start >= e.header_offset + e.file_size
                        for start, n in accesses
                    )
                )

    def test_no_load(self):
        with patch("pickle.loads", side_effect=AssertionError), patch(
            "torch.load", side_effect=AssertionError
        ):
            with self.assertRaises(ValueError):
                state_dict(b"cunsupported\nconstructor\n)R.")

    def test_invalid_sources(self):
        for bad in [
            "./../weights",
            "https://example.net/some/model",
            "x/y/tree/main/../data",
        ]:
            with self.assertRaises(ValueError):
                catalog(bad)

    def test_nested_training_state_is_inert(self):
        buf = io.BytesIO()
        torch.save(
            {
                "epoch": 4,
                "state_dict": {"a.weight": torch.ones(2, 3)},
                "history": [{"top": 1.2}],
                "optimizer": {0: {"params": [0, 1]}},
            },
            buf,
        )
        data = buf.getvalue()
        with patch("pickle.loads", side_effect=AssertionError), patch(
            "torch.load", side_effect=AssertionError
        ):
            self.assertEqual(
                zip_manifest(lambda offset, n: data[offset : offset + n], len(data))[
                    "a.weight"
                ]["shape"],
                (2, 3),
            )
