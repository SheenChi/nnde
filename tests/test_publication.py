import hashlib
import tempfile
import unittest
from pathlib import Path

from deploy.fixtures import read_config
from deploy.release import stage_public


class Publication(unittest.TestCase):
    def test_stage_only_reviewed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "deploy").mkdir()
            manifest = root / "deploy/public-files.txt"
            manifest.write_text("deploy/public-files.txt\n")
            (root / "deploy/unreviewed.txt").touch()
            stage_public(root, root / "output")
            self.assertFalse((root / "output/deploy/unreviewed.txt").exists())
            (root / "alias").symlink_to(root / "deploy", target_is_directory=True)
            for name in ("alias/unreviewed.txt", "../escape", str(manifest), ".git/config"):
                manifest.write_text(name + "\n")
                with self.assertRaises(ValueError):
                    stage_public(root, root / "output")

    def test_pinned_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            ref = {"source": "test/repo", "sha256": hashlib.sha256(b"{}").hexdigest()}
            (cache / ("a" * 40)).write_bytes(b"{}")
            self.assertEqual(read_config(ref, "a" * 40, "config", cache), {})
            (cache / ("a" * 40)).write_bytes(b"[]")
            for rev in ("main", "a" * 40):
                with self.assertRaises(ValueError):
                    read_config(ref, rev, "config", cache)
