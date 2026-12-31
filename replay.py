"""Rebuild a masked test from authorized data. Print checks only. Never export test coordinates."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from score import load

ROOT = Path(__file__).resolve().parent
REGISTRY_HASH = "705a840e2d46d6b125aeaedb1f9d649dfc81aba31c5221406a1270abee8963c6"
COMPARISON_HASH = "1a187ee21e5d65f615c619467560a2ec269e6f9680756412e1a7bff21559b29d"
DATA_HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registry():
    path = ROOT / "replay_inputs.json"
    check(sha(path) == REGISTRY_HASH, "The replay registry changed")
    return json.loads(path.read_text(encoding="utf8"))


def charts(index, shard_dir, tmp):
    """Rebuild only the selected grids from locally provided ATLAS-15k shards."""
    import numpy as np
    from PIL import Image
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Install pyarrow==25.0.1 for ATLAS replay only") from exc

    result = {}
    for num in sorted({v["record"]["shard"] for v in index.values()}):
        selected = {v["record"]["row"]: v for v in index.values() if v["record"]["shard"] == num}
        meta = next(iter(selected.values()))["shard"]
        name = Path(meta["path"]).name
        path = next((p for p in [shard_dir/name, shard_dir/"data"/name] if p.is_file()), None)
        check(path is not None, f"Missing ATLAS file {name}")
        check(sha(path) == meta["lfs"]["oid"], f"ATLAS digest mismatch for {name}")
        i = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["id", "x", "y", "z"], use_threads=False):
            for j in range(batch.num_rows):
                i += 1
                if i not in selected:
                    continue
                record = selected[i]["record"]
                key = record["id"]
                check(record["3DINK_PRIZE_ALLOWED"] and batch.column(0)[j].as_py() == key, "Patch mismatch")
                xyz = []
                for axis in range(1, 4):
                    a = batch.column(axis)[j].values
                    n = len(a[0])
                    check(np.all(np.diff(a.offsets.to_numpy()) == n), "Irregular patch")
                    u = a.flatten().to_numpy().reshape(len(a), n)
                    check(u.dtype == np.float32 and [n*2, len(a)*2] == record["size_vx"], "Patch scale")
                    xyz.append(u[((len(a)-1) % 10)//2::10, ((n-1) % 10)//2::10])
                check(hashlib.sha256(np.stack(xyz, -1).tobytes()).hexdigest() == selected[i]["grid"], "Grid mismatch")
                d = tmp / (key + ".tifxyz")
                d.mkdir()
                metadata = dict(format="tifxyz", uuid=key, type="seg", scale=[.05, .05], source="ATLAS-15k",
                                scan=record["scan"], row=record["row"], shard=record["shard"])
                (d / "meta.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
                for axis, v in zip("xyz", xyz, strict=True):
                    Image.fromarray(v).save(d / f"{axis}.tif", compression="raw")
                result[key] = d
    check(result.keys() == index.keys(), "Incomplete ATLAS extraction")
    return result


def check_case(u, t, ref, chart, fields, temp, report=None):
    import surface as sf
    np = sf.np
    ct, m7 = fields / "ct", fields / "m7"
    sf.register(t["scan"], chart, ct, m7, temp / "unused")
    grid, _ = sf.rv.read_chart(chart)
    mask = np.array([[x == "1" for x in row] for row in t["mask"]], dtype=bool)
    y, x = t["origin"]
    sub = grid[y-3:y-3+mask.shape[0], x-3:x-3+mask.shape[1]]
    mask_hash, seed_hash, prediction_hash = t["digests"]
    check(sf.digest(mask) == mask_hash and mask.sum() == int(ref["positions"]), f"{u} mask")
    target = sub[mask].astype("f8")
    sub[mask] = -1
    # Only the masked surface goes to the frozen engine.
    _, bank, record = sf.run(grid, t["scan"], y, x, ct, m7, np.zeros(grid.shape[:2], bool))
    small = record["domain"] == "small"
    method = "R33" if small else "R26B"
    state = record["state" if small else "base_state"]
    hold = record["hold" if small else "base_hold"]
    check(method == ref["method"] and state == ref["decision"] and hold == ref["reason"],
          f"{u} decision changed")
    check(sf.digest(bank["mask"]) == mask_hash and sf.digest(bank["bending"]) == seed_hash,
          f"{u} initial geometry changed")
    estimate = bank["candidate" if small else "previous"][mask]
    check(sf.digest(estimate.astype("f4")) == prediction_hash, f"{u} float32 prediction changed")
    err = np.linalg.norm(estimate - target, axis=1)
    bend = np.linalg.norm(bank["bending"][mask] - target, axis=1)
    for error, name in [(err, "estimate"), (bend, "bending")]:
        check(abs(float(error.mean()) - float(ref[name])) < 1e-4, f"{u} {name} error changed")
    if report is not None:
        check(state == "preview" and not hold, f"{u} is withheld")
        # The guide surface may only be restored after the forecast has been checked.
        guide = sub.astype("f8")
        guide[mask] = target
        candidate = bank["candidate" if small else "previous"]
        report.add(u, ref, fields, temp, guide, mask, bank["bending"], candidate)
    vc = f"{float(ref['vc3d_48']):.4f}" if ref["vc3d_48"] else "unavailable"
    return (f"{u}  {method}  {state}  mean {err.mean():.4f}  bending {bend.mean():.4f}  "
            f"recorded VC3D 48 {vc}")


def main():
    check(__debug__, "Use Python without optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", help="IDs, or one of native, all, previews, losses")
    parser.add_argument("--compare", type=Path, metavar="NEW.html",
                        help="Render matched surface and CT panels for preview cases only")
    parser.add_argument("--vc-appimage", type=Path, metavar="VC3D.AppImage",
                        help="With --compare, verify and run the pinned Linux build instead of bending")
    parser.add_argument("--cache", type=Path, default=Path("validation-data"))
    parser.add_argument("--atlas-dir", type=Path, help="Folder with the original ATLAS-15k Parquet shards")
    parser.add_argument("--fetch", action="store_true", help="Download registered inputs after checking source terms")
    parser.add_argument("--plan", action="store_true", help="Show requirements without downloads or model imports")
    args = parser.parse_args()
    check(not (args.fetch and args.plan), "Choose a plan or a run")
    data = registry()
    check(args.compare is not None or not args.vc_appimage, "--vc-appimage requires --compare NEW.html")
    expected = {r["case"]: r for r in load("gap_errors.csv")}
    ids = args.cases
    if ids in (["previews"], ["losses"]):
        ids = [u for u, row in expected.items() if row["decision"] == "preview" and
               (args.cases == ["previews"] or float(row["estimate"]) > float(row["vc3d_48"]) + 1e-9)]
    if ids in (["all"], ["native"]):
        ids = [u for u in data["cases"] if args.cases == ["all"] or not u.startswith("C")]
    check(len(set(ids)) == len(ids) and set(ids) <= set(data["cases"]), "Use distinct IDs from gap_errors.csv")
    entries = {u: data["cases"][u] for u in ids}
    files = {name for t in entries.values() for name in t["files"]}
    extras = {u: [] for u in ids}
    if args.compare:
        check(args.compare.suffix.lower() == ".html", "Choose a new .html filename")
        withheld = [u for u in ids if expected[u]["decision"] != "preview"]
        check(not withheld, "Cannot render withheld cases: " + ", ".join(withheld) +
              ". Omit --compare to check their decisions.")
        path = ROOT / "comparison_inputs.json"
        check(sha(path) == COMPARISON_HASH, "The comparison registry changed")
        compare_data = json.loads(path.read_text(encoding="utf8"))
        check(data["files"].keys().isdisjoint(compare_data["files"]), "Conflicting inputs")
        data["files"].update(compare_data["files"])
        for u in ids:
            extras[u] = [n for n in compare_data["cases"][u]["extra"] if args.vc_appimage or "/ct/" in n]
            files.update(extras[u])
        print("Matched display with", "VC3D b9f18a7 (supply the Linux AppImage)" if args.vc_appimage
              else "bending (VC3D numbers from the study only)")
    size = sum(data["files"][f][1] for f in files)
    patches = {t["chart"]: data["atlas"][t["chart"]] for t in entries.values() if t["chart"] in data["atlas"]}
    print(f"{len(ids)} gaps, {len(files)} registered files, {size / 1e6:.1f} MB before cache hits.", flush=True)
    for name in sorted({p["shard"]["path"] for p in patches.values()}):
        print("Supply separately:", name)
    if args.plan:
        return
    import surface as sf
    check(not args.cache.is_symlink(), "Use an ordinary cache directory")
    cache = args.cache.resolve()
    if patches:
        check(args.atlas_dir is not None, "ATLAS cases need --atlas-dir. See REPLAY.md")
    if args.compare:
        check(not args.compare.exists() and not args.compare.is_symlink(), "Use a new HTML output name")
        check(args.compare.parent.is_dir(), "Create the output directory first")
        check(not args.compare.resolve().is_relative_to(cache), "Save the comparison outside the data cache")
        if args.vc_appimage:
            check(args.vc_appimage.is_file(), "Supply the local VC3D b9f18a7 AppImage. See REPLAY.md")
    cache.mkdir(parents=True, exist_ok=True)

    def acquire(name):
        path, length, digest = data["files"][name]
        sf.prepare(cache, dict(name=name, bytes=length, sha256=digest, url=DATA_HOST+path), args.fetch)

    with tempfile.TemporaryDirectory(dir=cache) as space:
        tmp = Path(space)
        report = None
        if args.compare:
            from compare import Report
            report = Report(args.vc_appimage, tmp, compare_data["cases"], cache, extras)
        atlas = charts(patches, args.atlas_dir, tmp) if patches else {}
        for u, t in entries.items():
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(acquire, t["files"] + extras[u]))
            # Only expose registered inputs for this case, even if the cache contains more tiles.
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                sub = Path(folder)
                for name in t["files"]:
                    f = sub / name
                    check(f.resolve().is_relative_to(sub), "Invalid path")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    os.link(cache / name, f)
                chart = atlas.get(t["chart"], sub / "charts" / (t["chart"] + ".tifxyz"))
                print(check_case(u, t, expected[u], chart, sub / "fields" / t["scan"], sub, report), flush=True)
        if report:
            report.save(args.compare, ids)
            print(f"Created local comparison {args.compare} with {8*len(ids)} images.")
    status = "VC3D inputs and outputs matched." if args.vc_appimage else "VC3D was not rerun."
    print(f"Matched {len(ids)} decisions and prediction digests. No repair exports. {status}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Replay stopped: {exc}")
