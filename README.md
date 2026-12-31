# Vesuvius Surface Repair

A hole in a papyrus tracing leaves part of the sheet unmapped. If a repair jumps to a neighboring layer, the flattened image used to look for ink can show fibers from the wrong sheet.

Surface Repair uses the surrounding grid, CT data and registered M7 predictions to propose missing 3D positions. It saves a **separate tifxyz review copy**, flags every proposed position and shows five CT sections. If the evidence is weak, it explains why it withheld the proposal. The source stays unchanged.

**On the 61 masked gaps offered for review, mean point error was 25.1% lower than VC3D inpainting** (1.486 vs 1.984 voxels, weighting three scans equally). Surface Repair came closer to the hidden tracing in 52 cases and VC3D in nine. The tool withheld 30 of 91 gaps. The comparison uses VC3D b9f18a7 with a 48-voxel margin.

[Two-page brief](reviewer-brief.pdf) · [Reproduce the comparison](REPLAY.md#compare-surfaces-and-ct-sections) · [Try a natural gap](#run-the-repair-tool)

![Outcomes for all 91 gaps. Error fell by 15.1% on 0814, 37.5% on 1203 and 20.1% on 1447 among the previews.](outcomes.svg)

In a separate series of 127 natural small gaps, the tool proposed 2,097 positions across 65 gaps and held 62. [Every field decision](natural_gaps.csv) is recorded. None was automatically approved.

The experiment measured agreement with existing tracings on familiar scans. It missed the planned sample size for independent chart families. Natural gaps have no verified answer. Treat every proposed position as pending review.

| What you want to do | Where to start |
| --- | --- |
| Verify the numbers offline | Run `python3.12 score.py` from this folder. Only the Python standard library is needed. |
| Reproduce a prediction from the scan | [Replay a masked gap](REPLAY.md) with a known answer, including a case favoring VC3D. |
| Compare fibers and CT sections | [Generate a local page](REPLAY.md#compare-surfaces-and-ct-sections) with two contrasting examples. The optional VC3D run checks the input and output of the external tool. |
| Propose a repair for your chart | [Find an eligible location and load the matching tiles](CHART_GUIDE.md). |
| Inspect evidence and limits | [Study results](EVIDENCE.md) · [Method and fitted parameters](METHOD.md) · [Data credits](ATTRIBUTION.md) |

## Run the repair tool

Use **Linux x86-64 and Python 3.12** for estimation. Install Python venv support, curl for downloads and C-Blosc v1 (Debian packages include `python3.12-venv`, `curl` and `libblosc1` where available). The filesystem must support hard links and glibc's `renameat2`. Run the following in Bash inside the extracted source folder, using normal Python without optimization. The tool runs on CPU. VC3D is optional for inspection.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validate.py --doctor
```

For the exact tested CPython 3.12 Linux x86-64 wheels, use `python -m pip install --require-hashes --only-binary=:all: -r dependencies.lock` in place of the install line. The doctor checks the release files and runtime. In a new terminal, return to the folder and activate the environment again.

### Inspect N012 on PHerc. 0814

Check [the source terms](ATTRIBUTION.md) before fetching. The first command retrieves about 56 MB of registered inputs. Downloads require an explicit `--fetch`. Omit that flag to reuse a populated cache offline. Use a fresh output name on each run.

```bash
python surface.py --example N012 --cache data --out review --fetch
python surface.py --chart data/charts/0814_5393dc5598ce.tifxyz --verify review
```

Open **review/review.html** in a browser. Compare the original surface with the proposed copy and follow both joins through the five CT sections. Expect 25 proposed positions, 126,178 known positions unchanged and zero approvals. Verification checks saved geometry and flags. Confirm the physical layer independently.

| File in the review folder | Purpose |
| --- | --- |
| `review.json` | Decision, warnings and file checks |
| `candidate.tifxyz/` | Separate surface with proposed positions |
| `filled_for_review.tif` and `filled.csv` | Mask and table of every proposed change |
| `review.html` | Local inspection page with embedded images |

### See what happens when the tool declines

```bash
python surface.py --example F002 --cache data --out held --fetch
```

This example requires about 61 MB before cache hits. Expect only `held/review.json`. The recorded reason is weak CT support. A hold is a completed decision. Missing or changed inputs are errors.

## Apply it to a different chart

Run `python surface.py --chart /path/to/source.tifxyz` to list candidate origins. The [chart guide](CHART_GUIDE.md) covers scan identity, zero-based grid indices, exclusion masks, CT and M7 acquisition, local processing and verification. Eligible gaps have 12–146 missing positions on a native 0.05-scale grid. Geometry and evidence checks can further restrict coverage.

Supported acquisitions are PHerc. 0814, 1203, 1447 and 0500P2. Only the first three contributed to the masked test. The N012 project also opened in VC3D b9f18a7 on Windows with both CT views visible. That was a viewer check of a precomputed export. The estimation workflow was tested on Linux.

## Compare the same hidden positions

The pairs below show errors at the same grid positions on four ATLAS-15k patches. The first three cases are closest to each scan’s median difference in mean error. C014 shows the largest advantage for VC3D among the previews.

![Paired 3D error maps. Surface Repair has lower error on C026, C046 and C036. VC3D has lower error on C014.](point-comparison.svg)

To see the fibers and corresponding native XY sections, start with two native tracings after the [Linux setup](#run-the-repair-tool). Check the [input terms](ATTRIBUTION.md) first. This first comparison uses bending as a baseline and displays recorded VC3D numbers. It needs about 120 MB of registered inputs.

```bash
python replay.py A001 A010 --compare comparison.html --fetch
```

Open the saved page in a browser. For a live VC3D comparison, [supply the study build](REPLAY.md#run-vc3d-on-the-same-inputs). You can [recreate the four cases above](REPLAY.md#recreate-the-four-maps-as-ct-views) or inspect [all nine cases where VC3D was closer](REPLAY.md#inspect-the-losses). No scan images or external binaries are in this repository.

## Tests and licensing

After running N012, use `python test_tiles.py`, `python test_review.py --cache data` and `python test_compare.py`. The tests use disposable outputs. Report issues with the case ID, environment and error message. Keep scan files and personal paths out of issue reports.

Dane Koontz directed this project with assistance from OpenAI ChatGPT. See the [MIT license](LICENSE) for the original software and [attribution and scope](ATTRIBUTION.md) for data, dependencies and fitted parameters. Third-party scans, charts, M7 fields, ATLAS shards, VC3D executables and CT illustrations are outside this source tree.
