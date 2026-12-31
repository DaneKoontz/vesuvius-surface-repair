"""Offline checks for the comparison path. No CT download or VC3D installation needed."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import replay
from compare import Report, np, panels, unpack


def run(*args):
    out = io.StringIO()
    with patch.object(sys, "argv", ["replay.py", *map(str, args)]), redirect_stdout(out):
        replay.main()
    return out.getvalue()


class ComparisonChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "panel.html"
        self.cache = self.root / "cache"
        self.args = ["--compare", self.out, "--cache", self.cache]

    def test_registry(self):
        data = replay.registry()
        source = replay.ROOT / "comparison_inputs.json"
        self.assertEqual(replay.sha(source), replay.COMPARISON_HASH)
        extra = json.loads(source.read_text())
        expected = {v["case"] for v in replay.load("gap_errors.csv") if v["decision"] == "preview"}
        self.assertEqual(set(extra["cases"]), expected)
        self.assertEqual(len(expected), 61)
        self.assertTrue(data["files"].keys().isdisjoint(extra["files"]))
        paths = set()
        for case, record in extra["cases"].items():
            t = data["cases"][case]
            self.assertRegex(record["input_float32"], "^[a-f0-9]{64}$")
            self.assertRegex(record["output_float64"], "^[a-f0-9]{64}$")
            self.assertTrue(set(record["extra"]).isdisjoint(t["files"]))
            self.assertEqual(len(record["extra"]), len(set(record["extra"])))
            for name in record["extra"]:
                self.assertRegex(name, f"^fields/{t['scan']}/(ct|m7)/[0-9]+/[0-9]+/[0-9]+$")
                self.assertTrue(name in extra["files"] or name in data["files"])
                paths.add(name)
        self.assertEqual(set(extra["files"]), paths - data["files"].keys())

    def test_plans(self):
        self.assertIn("2 gaps, 89 registered files", run("A001", "A010", *self.args, "--plan"))
        for group, count in [("losses", 9), ("previews", 61)]:
            msg = run(group, *self.args, "--plan", "--vc-appimage", "unused")
            self.assertIn(f"{count} gaps,", msg)
            self.assertIn("VC3D b9f18a7", msg)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.out.exists())

    def test_held_cases(self):
        with self.assertRaisesRegex(ValueError, "withheld cases: A003"):
            run("A001", "A003", *self.args)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.out.exists())

    def test_missing_data(self):
        with self.assertRaisesRegex(ValueError, "Missing source"):
            run("A001", *self.args)
        self.assertFalse(self.out.exists())

    def test_separate_output(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            run("A001", "--compare", self.root / "inside.html", "--cache", self.root)
        self.out.write_text("keep me")
        with self.assertRaisesRegex(ValueError, "new HTML"):
            run("A001", *self.args)
        self.assertEqual(self.out.read_text(), "keep me")

    def test_binary_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "requires --compare"):
            run("A001", "--vc-appimage", "unused")
        with self.assertRaisesRegex(ValueError, "Supply the local"):
            run("A001", *self.args, "--vc-appimage", self.root / "absent")
        path = self.root / "sample"
        path.write_bytes(b"invalid")
        with patch("compare.checked_run") as call:
            with self.assertRaisesRegex(ValueError, "Expected the"):
                unpack(path, self.root)
            call.assert_not_called()

    def test_no_partial_output(self):
        report = Report(None, self.root, {}, self.cache, {})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.save(self.out, ["A001"])
        self.assertFalse(self.out.exists())

    def test_matched_views(self):
        # Small artificial ramp, explicitly independent of all scan inputs.
        class Ramp:
            lo = np.zeros(3, dtype=int)
            arr = np.broadcast_to(np.arange(150, dtype="u1"), (150, 150, 150))
            present = np.ones_like(arr, dtype=bool)

            def sample(self, pts):
                return pts[..., 0], np.ones(pts.shape[:2], dtype=bool)

        y, x = np.mgrid[:7, :7]
        q = np.stack([10+x*20, 10+y*20, 50+y*4], -1).astype(float)
        mask = np.zeros((7, 7), dtype=bool)
        mask[2:5, 2:5] = True
        level, uv, xy = panels(Ramp(), mask, [q, q, q])
        self.assertEqual(level, 62)
        self.assertEqual(len(uv), 4)
        self.assertEqual(len(xy), 4)
        self.assertNotEqual(uv[0].tobytes(), uv[1].tobytes())
        self.assertEqual(uv[1].tobytes(), uv[3].tobytes())
        self.assertEqual(len({p.size for p in xy}), 1)
        self.assertNotEqual(xy[0].tobytes(), xy[1].tobytes())


if __name__ == "__main__":
    unittest.main()
