"""CPU-only checks. No torch, checkpoint downloads or reference images needed."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from synthesis.generate import generate
from synthesis.settings import CLASSES, PROMPTS, sample, training_prompts


class FakeImage:
    def save(self, target, format):
        target.write_bytes(b"fixture")


class PipelineTests(unittest.TestCase):
    def test_templates(self):
        for label in CLASSES:
            self.assertEqual(len(set(training_prompts(label, 1))), 8)
            self.assertEqual(len(set(training_prompts(label, 2))), 19)
            self.assertTrue(sample(label, 42, 1)["prompt"].startswith(CLASSES[label]["trigger"]))

    def test_sampling_space(self):
        for key, n in (("tank", 76), ("common", 48)):
            space = PROMPTS[key]
            for name, size in (("environments", n), ("viewpoints", 12), ("conditions", 12)):
                self.assertEqual(len(set(space[name])), size)

    def test_random_access(self):
        rows = [sample("tank", 23, i) for i in range(1, 11)]
        self.assertEqual(rows[9], sample("tank", 23, 10))
        self.assertTrue(all(7.0 <= row["guidance_scale"] <= 8.5 for row in rows))
        self.assertNotEqual(rows[9], sample("tank", 24, 10))

    @patch("synthesis.generate.build_renderer")
    def test_resume_and_guards(self, build):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "adapter.safetensors"
            weights.write_bytes(b"test")
            args = argparse.Namespace(label="apc", seed=42, count=3, steps=80,
                                      weights=weights, out=root / "run")
            render = build.return_value
            render.side_effect = [FakeImage(), InterruptedError()]
            with self.assertRaises(InterruptedError):
                generate(args)
            render.side_effect = None
            render.return_value = FakeImage()
            render.reset_mock()
            generate(args)
            self.assertEqual(render.call_count, 2)
            metadata = json.loads((args.out / "metadata.json").read_text())
            self.assertEqual([r["index"] for r in metadata], [1, 2, 3])
            build.reset_mock()
            generate(args)
            build.assert_not_called()
            weights.write_bytes(b"other")
            with self.assertRaises(ValueError):
                generate(args)


if __name__ == "__main__":
    unittest.main()
