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

## What a match means

The replay checks deterministic predictions against the recorded experiment. It does not invoke VC3D, train a model or establish correct layer identity. VC3D values are from the earlier external run. The coordinates of held proposals stay in memory only. Across machines, floating-point differences can cause a digest mismatch. Report the case ID, platform, Python version and failure message, excluding any personal paths or data.
