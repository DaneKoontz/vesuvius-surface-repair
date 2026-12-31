# Reproduce a masked gap

For a quick check, run `python3.12 score.py` at the repository root. It needs only the Python standard library. It checks the recorded distance distributions for all 91 cases and reproduces the results in [EVIDENCE.md](EVIDENCE.md). The following steps run the actual estimator.

## First check the download size

Use the [Linux setup](README.md#run-the-repair-tool). Read [input terms](ATTRIBUTION.md) before requesting files. Each plan reports a maximum total before cache hits and identifies any additional ATLAS files. A plan never fetches data.

```bash
python replay.py A001 --plan
python replay.py A001 A010 A011 A003 B018 D002 --plan
```

## Run one example

The first command below retrieves about 55 MB of public data for PHerc. 1203. Run the second to repeat entirely from the verified cache. The replay never exports a repair, even when the estimator would have allowed a preview.

```bash
python replay.py A001 --fetch
python replay.py A001
```

Expect a preview decision from R33, mean error 0.8609 voxels and recorded VC3D error 1.9997. The script removes target positions from a working array before inference. It checks the mask, initial geometry, method, decision, hold reason and a digest of all predicted XYZ values at float32 precision. It compares the new mean errors for the selected method and bending with the recorded values to within 0.0001 voxel. The temporary workspace is removed after use. The input cache remains for reuse.

## Check contrary outcomes

```bash
python replay.py A010 A011 A003 B018 D002 --fetch
```

A010 favors VC3D. A011 is the largest improvement among previews. A003 was withheld. B018 and D002 exercise the other two scans. For all 43 native controls, plan about 3.31 GB of files before cache hits.

```bash
python replay.py native --fetch
```

## Include ATLAS

The 48 ATLAS cases require local copies of the original [ATLAS-15k dataset files](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f/data). Obtain the needed files under their terms. Put the original filenames directly in one folder or its `data` subfolder. The adapter checks the full file digest, patch ID, grid size and sampled grid bytes.

| Scan | Local file |
| --- | --- |
| PHerc. 0814 | `train-00010-of-00018.parquet` |
| PHerc. 1203 | `train-00013-of-00018.parquet` |
| PHerc. 1447 | `train-00016-of-00018.parquet` |

```bash
python -m pip install pyarrow==25.0.1
python replay.py C043 --plan
python replay.py C043 --atlas-dir /path/to/shards --fetch
python replay.py all --plan
python replay.py all --atlas-dir /path/to/shards --fetch
```

The full plan has 4,361 registered files totaling 6.67 GB plus three local shards of about 1.4 GB combined. Allow additional temporary disk space. Use `--cache /path/to/local/folder` on a local filesystem with hard-link support. Use a separate, trusted cache for this test. The downloader accepts only registered Vesuvius URLs and checks size and SHA-256. An absent or changed input stops the run. To retry, keep the exact inputs or choose a new cache. Never edit expected hashes to force a match.

## Compare surfaces and CT sections

After the [Linux setup](README.md#run-the-repair-tool), run from the repository root. Use a private, writable cache on a local filesystem. Check the [source terms](ATTRIBUTION.md) first. The example takes about 120 MB of inputs. No ATLAS shards or VC3D installation are needed.

```bash
python replay.py A001 A010 --compare comparison.html --plan
python replay.py A001 A010 --compare comparison.html --fetch
```

Open `comparison.html` locally. The files stay on your computer. After the page is built it needs neither JavaScript nor a network connection to display the images. Use a new output name outside the cache for each run. To repeat from a verified cache, omit `--fetch`.

* A001 favors Surface Repair. A010 favors both bending and the recorded VC3D run.
* Look at the fibers across the hatched region, then compare the overlaid traces with the raw CT. Use the controls below each panel to enlarge the estimates or isolate the raw slice.
* The first row samples CT along the masked surface, the intact tracing and both estimates using the same contrast limits. The second row shows a single shared native XY section through the rounded median depth of the hidden points. White indicates the surrounding grid. Colored lines mark triangles that touch the gap. The tracing supplies the depth for display only.
* The displayed errors use all hidden points in 3D. A single slice cannot verify sheet identity. The reference is an existing tracing, which can itself contain errors.
* The default last view shows **bending**. VC3D numbers in this mode are archived values. Supply the separate executable below for actual VC3D images.

## Run VC3D on the same inputs

Obtain the [archived release](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-501649850) from ScrollPrize. Use the [Linux x86-64 AppImage for b9f18a7](https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-501649850/VC3D-b9f18a7-2026-12-29-linux-x86_64.AppImage) dated December 29, 2026. Follow its upstream terms. Keep it outside the repository. Edit the first line if your download is elsewhere.

```bash
vc="$HOME/Downloads/VC3D-b9f18a7-2026-12-29-linux-x86_64.AppImage"
python replay.py A001 A010 --compare live.html --vc-appimage "$vc" --plan
python replay.py A001 A010 --compare live.html --vc-appimage "$vc" --fetch
```

The second run uses about 125 MB of registered data before cache hits, plus the 138 MB AppImage. Use a local cache that permits executing files and allow at least 1 GB of additional temporary space. The script checks a temporary copy of the AppImage against SHA-256 `bd1441370141f224a0f27cff516362b28507e3fe42f5a4bb76492814eaea77da` before extracting or executing it. Only supply trusted software. This option runs external programs under your user account. It never installs them or fetches them for you.

The console should report that VC3D inputs and outputs matched. Open `live.html` and check the labels and errors.

| Gap | Surface Repair | VC3D | Closer to the tracing |
| --- | ---: | ---: | --- |
| A001 | 0.8609 | 1.9997 | Surface Repair |
| A010 | 1.2151 | 1.0241 | VC3D |

## Recreate the four maps as CT views

First [supply the ATLAS files](#include-atlas) and set `vc` as above. Replace the example folder with the one containing the three Parquet files. The command uses up to 445 MB of registered files in addition to the shards and AppImage.

```bash
shards=/path/to/shards
python replay.py C026 C046 C036 C014 --compare three-scans.html --vc-appimage "$vc" --atlas-dir "$shards" --fetch
```

The [selection rule](EVIDENCE.md#reading-the-paired-maps) gives one example per scan near its median difference and the largest loss among previews. The page pairs each surface with its matching cross-section. C014 should favor VC3D. The static README maps encode point errors, while this command shows the source CT views.

## Inspect the losses

Use the same `vc` and `shards` variables to inspect all nine previews where the original VC3D run had lower mean error. Expect about 641 MB of registered files before cache hits, plus the three shards and AppImage.

```bash
python replay.py losses --compare losses.html --atlas-dir "$shards" --vc-appimage "$vc" --fetch
```

Replace `losses` with `previews` and choose a new filename to request all 61 previews. Start with `--plan` in place of `--fetch` to check the input size (about 7.26 GB before cache hits plus the shards). For an individual case, use its ID. The comparison page accepts only previews. To check a held decision without generating images, use the original replay command, for example `python replay.py A003 --fetch`.

## What a match means

The ordinary replay checks deterministic predictions against the recorded experiment. The estimator receives only its original registered inputs. Once it finishes, [the comparison registry](comparison_inputs.json) supplies checksums for the extra tiles needed to cover each full display window and, optionally, the external tool. An incomplete crop stops the comparison. The default run never launches VC3D.

The external check derives the crop from three visible rings, adds a 48-voxel margin, masks the targets and pads the input by 16 grid positions. It generates normals from M7 and runs `vc_grow_seg_from_seed --inpaint` with CT, native pitch, one thread and seed 1. It verifies the padded float32 input and the complete unpadded float64 output in scan coordinates, including every unchanged anchor. The source is never edited. Comparison mode writes an HTML page only after every selected case passes. The page embeds derived images, so review the [upstream licenses](ATTRIBUTION.md) before sharing it.

A match establishes reproducibility on these inputs. It cannot establish correct layer identity, accuracy on new scrolls or a verified natural repair. Floating-point differences across machines can cause a digest mismatch. Report the case ID, platform, Python version and failure message without personal paths or source data. Leave the expected hashes unchanged.
