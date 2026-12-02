"""Validate package metadata and links in the public documentation."""

import re
import tomllib
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

import seismic_inversion_ml

ROOT = Path(__file__).resolve().parents[1]


class ProjectFilesTests(unittest.TestCase):
    def test_version_matches_metadata(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(seismic_inversion_ml.__version__, metadata["project"]["version"])
        self.assertTrue(any(dep.startswith("numpy") for dep in metadata["project"]["dependencies"]))
        self.assertNotIn("devito", " ".join(metadata["project"]["dependencies"]))

    def test_documented_project_layout(self):
        for folder in (
            "src/seismic_inversion_ml",
            "examples",
            "docs",
            "benchmarks",
            "scripts",
            "tests",
            "data/manifests",
            "configs",
        ):
            with self.subTest(folder=folder):
                self.assertTrue((ROOT / folder).is_dir())
        for name in ("README.md", "LICENSE", "CITATION.cff"):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())

    def test_local_document_links(self):
        files = [ROOT / "README.md"]
        for folder in ("configs", "data", "scripts", "tests"):
            files.extend((ROOT / folder).glob("*.md"))
        for folder in ("docs", "benchmarks", "examples", "src", "data/manifests"):
            files.extend((ROOT / folder).rglob("*.md"))
        for path in sorted(set(files)):
            for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                with self.subTest(document=path.relative_to(ROOT), target=target):
                    self.assertTrue((path.parent / unquote(parsed.path)).exists())


if __name__ == "__main__":
    unittest.main()
