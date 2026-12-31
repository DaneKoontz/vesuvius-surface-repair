"""Optional local comparisons for verified masked previews. See REPLAY.md."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import surface as sf
import inspection
import sections20
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from score import load

np = sf.np
check = sf.check
APP_SHA256 = "bd1441370141f224a0f27cff516362b28507e3fe42f5a4bb76492814eaea77da"
MICRONS = {"0814": 9.362, "1203": 9.362, "1447": 8.64}
VOLUMES = {"0814": "20250804134230", "1203": "20250820131727", "1447": "20250521151220"}


def checked_run(command, folder, label):
    # No shell, no installation and no automatic download of executable code.
    with tempfile.TemporaryFile() as log:
        try:
            p = subprocess.run(command, cwd=folder, timeout=180, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{label} exceeded 180 seconds") from exc
        if p.returncode:
            log.seek(max(0, log.tell() - 400))
            reason = log.read().decode(errors="replace").replace(str(folder), "<temporary>")
            raise ValueError(f"{label} exited {p.returncode}. {reason.strip()}")


def unpack(app, work):
    """Check the exact binary in a private directory before allowing execution."""
    import hashlib

    check(app.is_file() and app.stat().st_size == 138447352, "Expected the b9f18a7 Linux AppImage")
    local = work / "vc.AppImage"
    shutil.copyfile(app, local)
    with local.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    check(digest == APP_SHA256, "VC3D digest mismatch. Nothing was executed.")
    local.chmod(0o700)
    checked_run([local, "--appimage-extract"], work, "VC3D extraction")
    return work / "squashfs-root" / "usr"


def zarr(root, data):
    """Write just the complete matched region as one uncompressed Zarr v2 level."""
    level = root / "0"
    level.mkdir(parents=True)
    axes = [dict(name=s, type="space") for s in "zyx"]
    datasets = [dict(path="0", coordinateTransformations=[dict(type="scale", scale=[1, 1, 1])])]
    meta = dict(version="0.4", name="volume", axes=axes, datasets=datasets)
    (root / ".zgroup").write_text(json.dumps(dict(zarr_format=2)))
    (root / ".zattrs").write_text(json.dumps(dict(multiscales=[meta])))
    header = dict(shape=data.shape, chunks=[128]*3, dtype="|u1", fill_value=0, order="C",
                  filters=None, dimension_separator="/", compressor=None, zarr_format=2)
    (level / ".zarray").write_text(json.dumps(header))
    for key in np.ndindex(*((np.array(data.shape)+127)//128)):
        dest = level.joinpath(*map(str, key))
        dest.parent.mkdir(exist_ok=True, parents=True)
        chunk = data[tuple(slice(i*128, i*128+128) for i in key)]
        np.pad(chunk, [(0, 128-i) for i in chunk.shape]).tofile(dest)


def region(path, lo, hi):
    # LocalField adds margins of 23 and 24. Require precisely [lo, hi) in native XYZ.
    field = sf.rv.LocalField(path, np.stack([lo+23, hi-24]))
    check(np.array_equal(field.lo, lo[::-1]) and field.arr.shape == tuple((hi-lo)[::-1])
          and field.present.all(), f"Incomplete {path.name} comparison region")
    return field


def external(usr, folder, scan, border, mask, lo, hi, ct, m7, receipt):
    """The external tool sees only the masked grid and local CT and M7 volumes."""
    def call(name, *args):
        lib = usr / "lib"
        checked_run([lib / "ld-linux-x86-64.so.2", "--library-path", lib,
                     usr / "bin" / name, *args], folder, name)

    check(sf.digest(border) == receipt["input_float32"], "VC3D input differs from the study")
    zarr(folder / "ct.zarr", ct.arr)
    zarr(folder / "m7.zarr", m7.arr)
    call("vc_gen_normalgrids", "-i", "m7.zarr", "-o", "grids", "--preview-every", "0")
    label = "base"
    src, dst = folder / label, folder / "base_out"
    src.mkdir()
    dst.mkdir()
    params = dict(voxelsize=MICRONS[scan], min_area_cm=0, thread_limit=1,
                  normal_grid_path=str(folder / "grids"))
    (folder / "params.json").write_text(json.dumps(params))
    for i, axis in enumerate("xyz"):
        Image.fromarray(border[..., i]).save(src / f"{axis}.tif")
    anchors = border[16:-16, 16:-16][~mask]
    meta = dict(format="tifxyz", type="seg", scale=[.05, .05], name=label, uuid=label,
                bbox=[anchors.min(0).tolist(), anchors.max(0).tolist()])
    (src / "meta.json").write_text(json.dumps(meta))
    call("vc_grow_seg_from_seed", "-v", "ct.zarr", "-p", "params.json", "--resume", src,
         "--inpaint", "-t", dst, "--rng-seed", "1")
    results = list(dst.glob("*/x.tif"))
    check(len(results) == 1, "Expected one VC3D result")
    box = results[0].parent
    scale = json.loads((box / "meta.json").read_text())["scale"]
    check(np.array_equal(np.asarray(scale, "f4"), np.array([.05, .05], "f4")), "VC3D scale changed")
    channels = []
    for axis in "xyz":
        with Image.open(box / f"{axis}.tif") as image:
            channels.append(np.array(image))
    q = np.stack(channels, -1)
    check(q.shape == border.shape, "VC3D grid size changed")
    q = q[16:-16, 16:-16].astype(float)
    check((q > 0).all() and (q < hi-lo-1).all(), "VC3D returned an incomplete or out-of-bounds patch")
    check(np.array_equal(q[~mask], anchors), "VC3D moved a known point")
    q += lo
    check(sf.digest(q) == receipt["output_float64"], "VC3D prediction differs from the study")
    return q


def compare_grids(usr, folder, scan, fields, seed, mask, receipt):
    # Derive the 48-voxel context from the three known rings only.
    edge = seed[~mask]
    lo = np.floor(edge.min(0)).astype(int)-48
    hi = np.ceil(edge.max(0)).astype(int)+49
    ct = region(fields / "ct", lo, hi)
    if usr is None:
        return ct, seed
    local = np.full(seed.shape, -1, dtype="f4")
    local[~mask] = edge-lo
    check(np.array_equal(local[~mask].astype(float)+lo, edge), "Inexact conversion of known points")
    border = np.pad(local, ((16, 16), (16, 16), (0, 0)), constant_values=-1)
    m7 = region(fields / "m7", lo, hi)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        other = external(usr, Path(tmp), scan, border, mask, lo, hi, ct, m7, receipt)
    return ct, other


def gray(values, valid, limits):
    """Use one contrast window per row. Hatch missing samples instead of guessing."""
    y, x = np.indices(values.shape)
    low, high = limits
    tone = np.rint(np.clip((values.astype(float)-low)*244/(high-low)+5, 5, 249)).astype("u1")
    rgb = np.repeat(tone[..., None], 3, axis=-1)
    rgb[~valid] = [16, 33, 45]
    rgb[(~valid) & ((x+y) % 11 == 0)] = [49, 69, 80]
    return Image.fromarray(rgb)


def panels(ct, mask, grids):
    """Three complete grids in the order reference, repair, comparator."""
    ref = grids[0]
    level = int(np.rint(np.median(ref[mask, 2])))
    h, w = (np.array(mask.shape)-1)*20
    uv = (np.mgrid[:h, :w]+.5)/20

    def interpolate(plane):
        return map_coordinates(plane, uv, order=1, prefilter=False)

    target = interpolate(mask.astype(float)) > 0
    samples, traces = [], []
    for grid in grids:
        xyz = np.stack([interpolate(g) for g in np.moveaxis(grid, -1, 0)], -1)
        samples.append(ct.sample(xyz))
        cuts = sections20.segments(grid, mask, level)
        traces.append((cuts[:, :, :2], cuts[:, :, 3].max(1) > 0))
    uv_limits = inspection.window(*samples[0])
    surfaces = [gray(samples[0][0], samples[0][1] & ~target, uv_limits)]
    surfaces.extend(gray(v, ok, uv_limits) for v, ok in samples)

    # Derive one shared field of view from the union of all highlighted traces.
    marks = [lines[flag].reshape(-1, 2) for lines, flag in traces if flag.any()]
    points = np.concatenate(marks) if marks else ref[mask, :2]
    lo, extent = ct.lo[::-1][:2], np.array(ct.arr.shape[::-1][:2])
    wh = np.minimum(extent, np.maximum([135, 110], np.ceil(np.ptp(points, axis=0)+[60, 58]).astype(int)))
    xy = np.clip(np.floor((points.max(0)+points.min(0)-wh)/2).astype(int), lo, lo+extent-wh)
    x, y = xy-lo
    width, height = wh
    check(0 <= level-ct.lo[0] < len(ct.arr), "Slice outside comparison region")
    sl = np.s_[level-ct.lo[0], y:y+height, x:x+width]
    raw, ok = ct.arr[sl], ct.present[sl]
    check(ok.all() and raw.size, "Incomplete CT section")
    scale = 3
    image = gray(raw, ok, inspection.window(raw, ok))
    plain = image.resize((width*scale, height*scale), Image.Resampling.NEAREST)
    sections = [plain]
    for (lines, flag), color in zip(traces, ("#eab044", "#51f5c7", "#ff9c8b"), strict=True):
        image = plain.copy()
        draw = ImageDraw.Draw(image)
        coords = np.rint((lines-xy+.5)*scale-.5).astype(int)
        for include, ink, thick in [(~flag, "#f3f9fc", 2), (flag, color, 4)]:
            for line in coords[include]:
                draw.line(list(line.ravel()), fill=ink, width=thick)
        sections.append(image)
    return level, surfaces, sections


def case_html(u, ref, ct, mask, guide, candidate, other, method):
    level, surfaces, sections = panels(ct, mask, [guide, candidate, other])
    err = [float(np.linalg.norm(q[mask]-guide[mask], axis=1).mean()) for q in [candidate, other]]
    alt = "vc3d_48" if method == "VC3D" else "bending"
    check(abs(err[1]-float(ref[alt])) < 1e-4, f"{u} alternate error changed")
    conclusion = ("Surface Repair closer" if err[0] < err[1] - 1e-9 else
                  f"{method} closer" if err[1] < err[0] - 1e-9 else "Equal mean error")
    scan = ref["scan"]
    labels = ["Original tracing", "Surface Repair", method]

    def row(images, titles, view):
        cells = []
        for image, name in zip(images, titles, strict=True):
            url = inspection.png(np.asarray(image))
            cells.append(f'<figure><figcaption>{name}</figcaption>'
                         f'<img alt="{u} · {view} · {name}" src="{url}"></figure>')
        kind = "xy" if view == "XY section" else "surface"
        return f'<div class="grid {kind}">' + "".join(cells) + '</div>'

    extra = (f'VC3D b9f18a7 rerun matched the archived input and output. '
             f'Bending error was {float(ref["bending"]):.4f} voxels.' if method == "VC3D" else
             f'VC3D was not run. Its recorded error was {float(ref["vc3d_48"]):.4f} voxels. '
             'Each row ends with the bending baseline.')
    source = "ATLAS-15k" if u.startswith("C") else "Native tracing"
    return f'''<article id="{u}">
    <div class="top"><div><small>PHerc. {scan} &nbsp; / &nbsp; {source} &nbsp; / &nbsp; {u}</small>
    <h2>{conclusion}</h2></div><div class="numbers"><b>Surface Repair &nbsp; {err[0]:.4f}</b>
    <b>{method} &nbsp; {err[1]:.4f}</b></div></div>
    <div class="meta">{ref["method"]} &nbsp; · &nbsp; {int(mask.sum())} hidden points &nbsp; · &nbsp;
    Mean distance in voxels &nbsp; · &nbsp; Lower is closer to the tracing</div>
    <h3>Surface <span>Sampled along each grid</span></h3>
    {row(surfaces, ["Masked input"]+labels, "surface")}
    <h3>Native XY &nbsp; / &nbsp; z = {level} <span>Same CT slice and contrast across the row</span></h3>
    {row(sections, ["Raw CT"]+labels, "XY section")}
    <div class="controls"><label><input class="focus" type="checkbox"> Enlarge both estimates</label>
    <label><input class="raw" type="checkbox"> Isolate the raw CT slice</label></div>
    <p>{extra}</p><small>Volume {VOLUMES[scan]} &nbsp; · &nbsp; Known grid points unchanged</small>
    &nbsp; <a href="#start">Back to cases</a></article>'''


START = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>Vesuvius Surface Repair · Matched CT comparisons</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f4f0;color:#152e3e;font:16px/1.5 system-ui,sans-serif}
main{width:min(1240px,95%);margin:0 auto}
header,footer{padding:28px 2%}header{border-top:6px solid #0c7167}
h1,h2,h3,p{margin:0 0 .5rem}h1{font:600 clamp(26px,4vw,43px)/1.1 Georgia,serif;margin:12px 0}
h2{font-size:clamp(20px,3vw,27px)}h3{font-size:17px;margin:20px 0 6px}
p{max-width:86ch}a{color:#075e63;text-underline-offset:3px}
small,span,.meta,figcaption{font-size:14px;color:#435d6b}
small{font-weight:640}h3 span{font-weight:400;margin-left:9px}
nav,.top,.numbers,.controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
nav{margin-top:15px}nav a{padding:5px 9px;background:white;border-radius:5px}
.top{justify-content:space-between} .numbers{font-variant-numeric:tabular-nums}
.numbers b:first-child{color:#006756}.numbers b:last-child{color:#a53a15}
article{padding:2.5%;margin:0 auto 24px;background:#fff;border:1px solid #d8dfdc;border-radius:12px}
.meta{border-bottom:1px solid #d8dfdc;padding-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
figure{margin:0;display:flex;flex-direction:column;min-width:0}
img{display:block;width:100%;aspect-ratio:1.24;object-fit:contain;background:#10212d;border-radius:4px}
figcaption{font-weight:650;margin-bottom:5px}figure:nth-child(3) figcaption{color:#006756}
figure:nth-child(4) figcaption{color:#a53a15}article p{margin-top:14px}
.controls{display:none;margin-top:12px;color:#234959;font-size:.92rem}
input{accent-color:#006756}label{cursor:pointer;padding:6px 0}
@supports selector(article:has(input:checked)){
 .controls{display:flex}
 article:has(.focus:checked) .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
 article:has(.focus:checked) .grid figure:nth-child(-n+2){display:none}
 article:has(.raw:checked) .grid.xy{grid-template-columns:1fr}
 article:has(.raw:checked) .grid.xy figure:first-child{display:flex;max-width:640px;width:100%;margin:auto}
 article:has(.raw:checked) .grid.xy figure:not(:first-child){display:none}
}
@media(max-width:710px){
 .grid{grid-template-columns:repeat(2,minmax(0,1fr))} body{font-size:15px}
 header{padding:18px 2%}h3 span{display:block;margin:0}
 article{padding:14px 10px}article:has(.focus:checked) .grid{grid-template-columns:1fr}
 .numbers{font-size:14px} .controls{gap:4px} small,span,.meta,figcaption{font-size:13px}
}
@media print{
 main{width:100%}body{font-size:10pt;background:#fff}nav,article>a,.controls{display:none}
 article{break-before:page;break-inside:avoid;border:none} img{max-height:22vh}
 .grid{grid-template-columns:repeat(4,minmax(0,1fr))!important}
 .grid figure{display:flex!important}
}
</style></head><body><main id="start"><header>
<small>VESUVIUS SURFACE REPAIR &nbsp; / &nbsp; MASKED GAPS</small>
<h1>Which estimate follows the tracing more closely?</h1>
<p>The hatching marks the masked region. Compare the fibers in each surface,
then follow the colored lines through the same CT slice. White lines cross the surrounding grid.
Each slice passes through the rounded median depth of the hidden points.</p>
<p>Errors use every hidden point in a gap. One slice cannot establish layer identity.
These tests measure agreement with existing tracings. Accuracy in natural gaps remains unknown.</p>"""

CREDITS = """<footer><h2>Sources and use</h2>
<p>CT crops and native tracings come from the Vesuvius Challenge and its contributors.
<a href="https://scrollprize.org/data#how-to-cite">Vesuvius Challenge – CT Scans of Herculaneum Papyri</a>.
Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph,
Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey,
Youssef Nader, C. Seth Parker and W. Brent Seales.</p>
<p>We sampled CT along surface grids, masked points, cropped sections, adjusted contrast
and overlaid tracing lines. Check <a href="https://scrollprize.org/data#licenses">source terms</a>
and <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a> before sharing.
The software license does not grant rights to the underlying data or these scan images.</p>
<p>ATLAS cases use Samir Lerognon’s <a href="https://huggingface.co/datasets/Qualzz20/ATLAS-15k">ATLAS-15k</a>.
Registered M7 fields come from the Vesuvius Challenge and the
<a href="https://huggingface.co/scrollprize/surface_m7_nnunet">Vesuvius Team</a>.
The VC3D baseline uses <a href="https://github.com/ScrollPrize/villa/commit/b9f18a78979dd63dc32fc779b5b2f9decb17f295">Volume Cartographer 3D b9f18a7</a>
from the ScrollPrize Villa contributors. See ATTRIBUTION.md and gap_sources.csv for full credits and source records.</p>
<p>Dane Koontz directed this research with substantial OpenAI ChatGPT assistance in design,
programming, testing, analysis and presentation.</p></footer></main></body></html>"""


class Report:
    """Keep panels in memory until the complete requested list has passed."""

    def __init__(self, app, work, receipts, cache, extras):
        self.usr = unpack(app, work) if app else None
        self.receipts, self.cache, self.extras = receipts, cache, extras
        self.cases = {}
        self.scans = set()

    def add(self, u, ref, fields, temp, guide, mask, seed, candidate):
        check(ref["decision"] == "preview", "Cannot display a held repair")
        check(ref["scan"] in VOLUMES and ref["method"] in ("R33", "R26B")
              and len(u) == 4 and u[0] in "ABCD" and u[1:].isdigit(), "Unknown comparison case")
        for q in [seed, candidate]:
            check(np.array_equal(q[~mask], guide[~mask]), f"{u} changed a known point")
        # Only now add the display tiles. The estimator has already finished.
        for name in self.extras[u]:
            dest = temp / name
            check(dest.resolve().is_relative_to(fields), "Invalid comparison input")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(self.cache / name, dest)
        scan = ref["scan"]
        self.scans.add(scan)
        try:
            ct, other = compare_grids(self.usr, temp, scan, fields, seed, mask, self.receipts[u])
            self.cases[u] = case_html(u, ref, ct, mask, guide, candidate, other,
                                      "VC3D" if self.usr else "Bending")
        except ValueError as exc:
            raise ValueError(f"{u} comparison stopped. {exc}") from exc

    def save(self, path, ids):
        check(list(self.cases) == ids, "Incomplete panel list")
        note = ("VC3D b9f18a7 rerun with three known rings and a 48-voxel margin." if self.usr else
                "The last image in each row shows bending. VC3D results are numerical records only.")
        links = "".join(f'<a href="#{u}">{u}</a>' for u in ids)
        scans = " · ".join(f'<a href="https://scrollprize.org/data_browser/PHerc{s}">PHerc. {s}</a>'
                           for s in sorted(self.scans))
        title = (f'<p><strong>{len(ids)} of the 61 preview cases shown.</strong> {note} '
                 'Across all 91 masked gaps, 30 were withheld. Use score.py for the full results.</p>')
        # Atomic, no overwrite. Nothing is linked until the whole document is closed.
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            tmp = Path(d) / "comparison.html"
            with tmp.open("x", encoding="utf8") as f:
                f.write(START + title + '<nav aria-label="Cases">' + links + '</nav></header>')
                f.writelines(self.cases.values())
                f.write('<p>Scan sources &nbsp; ' + scans + '</p>' + CREDITS)
            os.link(tmp, path)
