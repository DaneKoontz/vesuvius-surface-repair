"""Check scalar errors, preview coverage and comparisons. Python 3.12, standard library only."""

import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
METHODS = ("estimate", "vc3d_48", "vc3d_32", "vc3d_88", "bending")
MISSING = {"vc3d_32": {"A014"}, "vc3d_48": {"A014"}, "vc3d_88": {"A014", "B024"}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    expected = [line.split("  ", 1)[0] for line in manifest if line.endswith("  " + name)]
    with (ROOT / name).open("rb") as stream:
        require(expected == [hashlib.file_digest(stream, "sha256").hexdigest()],
                f"{name} differs from the distributed checksums")
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_errors(gaps, points):
    """Each method is sorted separately within a gap. Rank does not encode location."""
    grouped = defaultdict(list)
    for r in points:
        grouped[r["case"]].append(r)
    require(len(gaps) == len(grouped) == 91 and len(points) == 6598, "Incomplete study")
    require(set(grouped) == {r["case"] for r in gaps}, "Inconsistent case IDs")
    severe = Counter()
    peak = 0.0
    for r in gaps:
        case = r["case"]
        rows = grouped[case]
        n = int(r["positions"])
        require(12 <= n <= 146 and r["method"] == ("R33" if n <= 91 else "R26B"),
                f"{case} method")
        require([int(t["rank"]) for t in rows] == list(range(1, n + 1)), f"{case} ranks")
        require(r["decision"] in ("preview", "held") and
                (r["decision"] == "held") == bool(r["reason"]), f"{case} decision")
        for m in METHODS:
            if case in MISSING.get(m, set()):
                require(not r[m] and all(not t[m] for t in rows), f"{case} unexpected {m}")
                continue
            v = [float(t[m]) for t in rows]
            require(v == sorted(v) and all(math.isfinite(x) and x >= 0.0 for x in v),
                    f"{case} invalid errors for {m}")
            mean = fmean(v)
            require(math.isclose(mean, float(r[m]), abs_tol=1e-12, rel_tol=0), f"{case} {m} mean")
            r[m] = mean
            if r["decision"] == "preview":
                severe[m] += sum(x > 12 for x in v)
                if m == "estimate":
                    peak = max(peak, max(v))
    require((severe["estimate"], severe["vc3d_48"]) == (0, 29), "Severe count")
    return severe, peak


def average(pairs, key):
    by_scan = defaultdict(list)
    for r in pairs:
        by_scan[r["scan"]].append(r[key])
    return fmean(fmean(values) for values in by_scan.values())


def compare(label, rows, key, expected):
    pairs = [r for r in rows if r[key] != ""]
    ours, reference = average(pairs, "estimate"), average(pairs, key)
    diffs = [r[key] - r["estimate"] for r in pairs]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    gain = 100 * (1 - ours / reference)
    require((len(pairs), wins, losses, round(gain, 1)) == expected, f"Unexpected {label} result")
    print(f"{label:<16} {len(pairs):3d}   {ours:7.4f}   {reference:7.4f}    {gain:5.1f}%    {wins:2d} / {losses:2d}")


def main():
    gaps = load("gap_errors.csv")
    severe, peak = check_errors(gaps, load("point_errors.csv"))
    shown = [r for r in gaps if r["decision"] == "preview"]
    counts = Counter(r["reason"] for r in gaps if r["decision"] == "held")
    require(len(shown) == 61 and sum(int(r["positions"]) for r in shown) == 4712, "Preview coverage")
    print("Verified recorded distances for 6,598 hidden positions across 91 gaps.")
    print("61 previews, 30 holds. Equal scan weighting. Mean error in native voxels.")
    print("Comparator       Pairs   Estimate  Reference  Reduction    W / L")
    for label, key, expected in [
        ("VC3D 48", "vc3d_48", (61, 52, 9, 25.1)),
        ("VC3D 32", "vc3d_32", (61, 48, 13, 23.6)),
        ("VC3D 88", "vc3d_88", (61, 51, 10, 25.1)),
        ("Bending", "bending", (61, 54, 7, 31.7)),
    ]:
        compare(label, shown, key, expected)
    print("Same previews, VC3D with 48-voxel margin, by scan")
    for scan, expected in [("0814", (16, 12, 4, 15.1)), ("1203", (26, 23, 3, 37.5)),
                           ("1447", (19, 17, 2, 20.1))]:
        compare("PHerc. " + scan, [r for r in shown if r["scan"] == scan], "vc3d_48", expected)
    print("Same previews by source, then by size. Groups overlap across splits.")
    for label, group, expected in [
        ("Native charts", [r for r in shown if not r["case"].startswith("C")], (16, 14, 2, 39.5)),
        ("ATLAS patches", [r for r in shown if r["case"].startswith("C")], (45, 38, 7, 20.8)),
        ("Small / R33", [r for r in shown if r["method"] == "R33"], (28, 20, 8, 16.7)),
        ("Large / R26B", [r for r in shown if r["method"] == "R26B"], (33, 32, 1, 29.6)),
    ]:
        compare(label, group, "vc3d_48", expected)
    print(f"Preview points over 12 voxels out of 4,712: {severe['estimate']} vs {severe['vc3d_48']}.")
    print(f"Highest estimate error in a preview: {peak:.3f} voxels.")
    print("Holds:", ", ".join(f"{n} {k}" for k, n in counts.most_common()))
    losses = sorted(r["case"] for r in shown if r["vc3d_48"] + 1e-9 < r["estimate"])
    print("VC3D 48 closer:", ", ".join(losses))
    print("Descriptive sensitivity, including withheld estimates")
    pairs = [r for r in gaps if r["vc3d_48"] != ""]
    compare("All pairs", pairs, "vc3d_48", (90, 78, 12, 63.9))
    ordered = sorted(pairs, key=lambda r: abs(r["estimate"] - r["vc3d_48"]))
    require(all(r["decision"] == "held" for r in ordered[-5:]), "Unexpected sensitivity set")
    compare("Trim largest 5", ordered[:-5], "vc3d_48", (85, 73, 12, 37.9))
    print("A014 has no paired result. The independent-family sampling minimum was missed.")
    print("This checks recorded distances. It cannot establish natural-gap accuracy.")
    natural = load("natural_gaps.csv")
    require(len({r["case"] for r in natural}) == len(natural) == 127, "Field count")
    require(all(r["accepted"] == "0" and r["decision"] in ("preview", "held") and
                int(r["proposed"]) == (int(r["positions"]) if r["decision"] == "preview" else 0)
                for r in natural), "Field export mismatch")
    counts = Counter(r["scan"] for r in natural if r["decision"] == "preview")
    require(counts == {"0814": 46, "1447": 15, "0500P2": 4}, "Field previews")
    require(sum(int(r["proposed"]) for r in natural) == 2097, "Field position count")
    print("Separate field series: 65 of 127 small gaps produced 2,097 proposals. None approved.")


if __name__ == "__main__":
    main()
