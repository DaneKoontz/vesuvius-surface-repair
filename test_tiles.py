"""Small offline tests for tile handling. No real chart, download or scan needed."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import tiles as t


class Inputs(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.folder = Path(self.work.name)
        self.chart = self.folder/"test chart"
        self.chart.mkdir()
        self.dest = self.folder/"new fields"
        self.site = dict(scroll="0814", acquisition="20250804134230", positions=25,
                         known_control=False, warning="", level_zero_zyx={
            k: dict(header_sha256=t.sha(k.encode()), relative_paths=["1/2/3"])
            for k in t.CHANNELS})
        self.opts = ["tiles.py", "--chart", str(self.chart), "--scroll", "0814",
                     "--row", "12", "--column", "16", "--dest", str(self.dest)]

    def cli(self, *extra):
        with patch.object(sys, "argv", self.opts+list(extra)), patch.object(t.rc, "plan", return_value=self.site), contextlib.redirect_stdout(io.StringIO()):
            t.main()

    def test_dry(self):
        with patch.object(t, "fetch_file", side_effect=AssertionError):
            self.cli()
        self.assertFalse(self.dest.exists())

    def test_origin(self):
        for name in ["../4", "1/2/3/", "-1/2/3", "a/b/c"]:
            self.site["level_zero_zyx"]["ct"]["relative_paths"] = [name]
            with self.assertRaises(ValueError):
                self.cli()

    def test_registered_levels(self):
        for s, cfg in t.registry()["levels"].items():
            self.assertEqual(cfg["acquisition"], t.rc.catalogue()["scans"][s]["acq"])
            self.site.update(scroll=s, acquisition=cfg["acquisition"])
            for name,url,cap,h in t.plan_files(self.site):
                self.assertTrue(url.startswith(t.ROOT))
                self.assertTrue(url.endswith("/0/"+name.split("/",1)[1]))

    def test_known_control(self):
        self.site["known_control"] = True
        with self.assertRaisesRegex(ValueError,"control"):
            self.cli("--fetch")

    def test_partial_download(self):
        def fail(url,p,*args):
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b"partial")
            raise OSError("unavailable")
        with patch.object(t,"fetch_file",side_effect=fail), self.assertRaises(OSError):
            self.cli("--fetch")
        self.assertEqual(list(self.folder.iterdir()), [self.chart])

    def test_unrelated_destination(self):
        self.opts[-1] = str(self.chart/"new")
        with self.assertRaisesRegex(ValueError, "separate"):
            self.cli("--fetch")

    def test_existing(self):
        self.dest.mkdir()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.cli("--fetch")

    def test_fetch_digest(self):
        p = self.folder/"bad"
        p.write_bytes(b"incorrect")
        with patch.object(t.subprocess,"run"), self.assertRaisesRegex(ValueError,"digest"):
            t.fetch_file(t.ROOT+"ct/0/.zarray",p,42,"not-a-match")

    def test_ct(self):
        t.tile_ok("ct",bytes(128**3))
        with self.assertRaises(ValueError):
            t.tile_ok("ct",bytes(128**3-1))

    def test_m7(self):
        for bad in (b"x",bytes(192)):
            with self.assertRaises(ValueError):
                t.tile_ok("m7",bad)

    def test_stale(self):
        self.dest.mkdir()
        t.rc.save(self.dest/"receipt.json",dict(site={},registry_sha256=t.REGISTRY))
        with self.assertRaisesRegex(ValueError,"different plan"):
            self.cli("--check")

    def test_recheck(self):
        def fake(url,p,limit,h):
            data=p.parent.name.encode() if h else b"tile"
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(data)
            return data
        with patch.object(t,"fetch_file",side_effect=fake), patch.object(t,"tile_ok"):
            self.cli("--fetch")
            self.cli("--check")
            p=self.dest/"ct/1/2/3"
            p.write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError,"differs"):
                self.cli("--check")
            p.unlink()
            with self.assertRaisesRegex(ValueError,"Missing"):
                self.cli("--check")


if __name__ == "__main__":
    unittest.main()
