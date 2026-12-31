"""Plan a native CT/M7 download. No network or new directory without --fetch."""
import argparse
import ctypes as c
import ctypes.util
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import surface  # loads the same frozen implementation as the export command
import review_copy as rc
from review_copy import check

REGISTRY = "e326a70df9edf7d78dc78cd3fd703643c2fd4bff66e46b974e6e1af4c0815414"
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MAX_TILE = 192**3 + 16
CHANNELS = ("ct", "m7")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def registry():
    b = Path(__file__).with_name("levels.json").read_bytes()
    check(sha(b) == REGISTRY, "Unrecognized source registry. Re-extract the software.")
    return json.loads(b)


def fetch_file(url, dst, limit, expected=None):
    check(url.startswith(ROOT) and ".." not in url, "Unexpected source URL.")
    dst.parent.mkdir(exist_ok=True, parents=True)
    cmd = ["curl", "-q", "--proto", "=https", "-fsS", "--retry", "2",
           "--max-time", "90", "--max-filesize", str(limit), "-o", str(dst), url]
    try:
        subprocess.run(cmd, check=True, timeout=285)
    except (subprocess.SubprocessError, OSError) as e:
        raise ValueError("Could not download "+url+". Check connectivity, data access and curl.") from e
    b = dst.read_bytes()
    check(0 < len(b) <= limit, "Unexpected size for "+url)
    if expected:
        check(sha(b) == expected, "Source digest changed for "+url)
    return b


def tile_ok(kind, b):
    if kind == "ct":
        check(len(b) == 128**3, "Truncated or oversized CT tile.")
        return
    check(kind == "m7" and 16 <= len(b) <= MAX_TILE, "Invalid M7 tile size.")
    # Validate the Blosc envelope and decoded length before the estimator reads it.
    lib = c.CDLL(ctypes.util.find_library("blosc") or "libblosc.so.1")
    validate = lib.blosc_cbuffer_validate
    validate.argtypes = (c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t))
    n = c.c_size_t()
    check(validate(b, len(b), c.byref(n)) == 0 and n.value == 192**3,
          "Unrecognized M7 compression or shape.")
    decode = lib.blosc_decompress_ctx
    decode.argtypes = (c.c_void_p, c.c_void_p, c.c_size_t, c.c_int)
    check(decode(b, c.create_string_buffer(n.value), n, 1) == n.value,
          "Could not decode M7 tile.")


def plan_files(plan):
    s = plan["scroll"]
    record = registry()["levels"][s]
    check(record["acquisition"] == plan["acquisition"], "Acquisition mismatch.")
    jobs = []
    for kind in CHANNELS:
        spec = plan["level_zero_zyx"][kind]
        url = record[kind]
        check(url.startswith(ROOT) and url.endswith("/0/.zarray"), "Unexpected field source.")
        jobs.append((kind+"/.zarray", url, 16384, spec["header_sha256"]))
        for key in spec["relative_paths"]:
            check(re.fullmatch(r"[0-9]+/[0-9]+/[0-9]+", key),
                  "Site extends outside supported volume. Check the coordinate frame.")
            jobs.append((kind+"/"+key, url[:-7]+key, 128**3 if kind == "ct" else MAX_TILE, None))
    return jobs


def sample(args):
    specs = registry()["examples"][args.sample]
    print("Four source files from", specs[0]["url"].rsplit("/", 1)[0],
          "•", sum(i["bytes"] for i in specs), "bytes")
    if not args.fetch:
        return
    with tempfile.TemporaryDirectory(dir=args.dest.parent) as d:
        folder = Path(d)/"sample"
        for spec in specs:
            fetch_file(spec["url"], folder/Path(spec["name"]).name, spec["bytes"], spec["sha256"])
        rc.read_inputs(folder, None)
        rc.commit_new(folder, args.dest)
    print("Source chart verified at", args.dest)


def fields(args):
    def plan():
        return rc.plan(args.chart, args.blocked, args.scroll, args.row, args.column)
    site = plan()
    check(not site["known_control"], "This is a recorded control. Do not export it.")
    jobs = plan_files(site)
    maximum = sum(j[2] for j in jobs)
    print("PHerc.", args.scroll, "•", site["acquisition"], "•", site["positions"],
          "positions •", len(jobs), "files • at most", (maximum+1048575)//1048576,
          "MiB of input files", flush=True)
    if site["warning"]:
        print("Caution •", site["warning"])
    if not args.fetch and not args.check:
        return
    if args.check:
        folder = args.dest
        receipt = rc.load(folder/"receipt.json")
        check(receipt.get("registry_sha256") == REGISTRY, "Receipt registry mismatch.")
        check(receipt["site"] == site, "This receipt belongs to a different plan.")
        recorded = receipt["files"]
    else:
        check(shutil.disk_usage(args.dest.parent).free >= maximum,
              "Insufficient free space for the maximum tile set. Try a different location.")
    def process(job):
        name, url, limit, expected = job
        p = folder/name
        if args.check:
            check(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit,
                  "Missing or invalid file "+name)
            b = p.read_bytes()
            if expected:
                check(sha(b) == expected, "Header mismatch for "+name)
        else:
            b = fetch_file(url, p, limit, expected)
        if not expected:
            tile_ok(name.split("/")[0], b)
        item = dict(bytes=len(b), sha256=sha(b))
        if args.check:
            check(recorded.get(name) == item, "File differs from the download receipt: "+name)
        return name, item
    def run():
        files = dict(process(job) for job in jobs if job[3])
        with ThreadPoolExecutor(6) as pool:
            files.update(pool.map(process, [j for j in jobs if not j[3]]))
        check(plan() == site, "Chart plan changed during the run.")
        return files
    if args.check:
        files = run()
        check(files == recorded, "Unexpected receipt contents.")
    else:
        with tempfile.TemporaryDirectory(dir=args.dest.parent) as d:
            folder = Path(d)/"fields"
            files = run()
            rc.save(folder/"receipt.json", dict(site=site, files=files, registry_sha256=REGISTRY))
            rc.commit_new(folder, args.dest)
    print("Checked", len(files), "files •", sum(i["bytes"] for i in files.values()),
          "bytes •", args.dest)


def main():
    check(__debug__, "Use ordinary Python without -O.")
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--chart", type=Path)
    source.add_argument("--sample", choices=["0814", "1447"], help="Get a practice chart only.")
    ap.add_argument("--scroll", choices=sorted(registry()["levels"]))
    ap.add_argument("--row", type=int)
    ap.add_argument("--column", type=int)
    ap.add_argument("--blocked", type=Path)
    ap.add_argument("--dest", required=True, type=Path, help="New sibling directory for downloads")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Contact the open data host after checking terms.")
    mode.add_argument("--check", action="store_true", help="Compare the local fields to their receipt offline.")
    args = ap.parse_args()
    site = [args.scroll, args.row, args.column]
    if args.sample:
        check(not args.check and args.blocked is None and all(v is None for v in site),
              "For a sample use --sample SCAN --dest DIR [--fetch].")
    else:
        check(all(v is not None for v in site), "Use --chart DIR --scroll ID --row Y --column X.")
    if args.fetch:
        check(args.dest.parent.is_dir(), "Create the parent folder first.")
        rc.unused(args.dest, [args.chart, args.blocked])
    (sample if args.sample else fields)(args)
    if not (args.fetch or args.check):
        print("Offline plan only. Review data terms before adding --fetch.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, AttributeError) as exc:
        sys.exit("Stopped • "+str(exc))
