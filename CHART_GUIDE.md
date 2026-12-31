# From a surface chart to a review copy

Install the software as described in README.md. Run the commands below from that folder in one Bash session. Output names must be new. The chart and local CT and M7 folders can be anywhere readable. Never work in a shared writable cache.

## 1. Identify the source

A native tifxyz folder contains meta.json and x.tif, y.tif, z.tif. The three TIFFs are unrotated, same-size, single-channel float32 planes with at most two million grid cells. They store native XYZ voxel coordinates at the supported grid scale [0.05, 0.05]. A missing position uses (-1, -1, -1). Use an original segmentation, preserving masks and acquisition metadata. The application rejects unresolved mask channels and unvalidated proposals as inputs.

Look up the PHerc. number and volume identifier on the segmentation's original project, download page or volume manifest. Match the entire acquisition ID in this table. The chart name alone is insufficient. A generic UUID such as output_tifxyz is not a scan ID. If the provenance is ambiguous, stop and recover it from the source. The code checks known chart identities and some embedded metadata, but an unfamiliar chart can lack them.

| --scroll | Acquisition | Native pitch | Level 0 Z × Y × X |
| --- | --- | --- | --- |
| 0814 | 20250804134230 | 9.362 µm | 19390 × 5784 × 5784 |
| 1203 | 20250820131727 | 9.362 µm | 18977 × 6844 × 6844 |
| 1447 | 20250521151220 | 8.64 µm | 24297 × 8343 × 8343 |
| 0500P2 | 20250820143440 | 9.362 µm | 7057 × 4196 × 4196 |

**Already have a chart?** Skip the sample download, set chart to its directory and scan to the matching ID. For a repeatable practice run, use the next commands after checking the data terms. The helper retrieves four chart files with pinned hashes from the Vesuvius Challenge open data host. You can omit --fetch to see the plan first.

```bash
chart=practice.tifxyz
scan=1447
python tiles.py --sample "$scan" --dest "$chart" --fetch
```

## 2. Locate an enclosed gap

```bash
python surface.py --chart "$chart"
```

Use the row and column on a line marked **eligible for scan check**. These are the zero-based top and left of the component's bounding box. They need not identify an empty pixel themselves. They are grid indices, independent of XYZ or the CT slice number. A listed gap can still be held. If using an exclusion TIFF, add --blocked "/path/to/exclusions.tif" to every --chart command, including the listing, acquisition, plan, export and verification. Each nonzero cell protects that location. Keep one unchanged mask throughout.

| Practice source | Row | Column | Positions | Frozen method | Downloaded fields |
| --- | ---: | ---: | ---: | --- | ---: |
| 1447 · S036 | 143 | 159 | 36 | R33 | 180.0 MB |
| 0814 · L115 | 97 | 253 | 115 | R26B | 345.7 MB |

For the larger example repeat step 1 with scan=0814 and a fresh chart name. Use row=97 and col=253 below, and fresh field and output names. For a different source substitute its own listing values.

```bash
row=143
col=159
fields=local-fields
out=my-review
site=(--chart "$chart" --scroll "$scan" --row "$row" --column "$col")
python surface.py "${site[@]}" --plan
```

The plan shows the acquisition, component size and relative tile paths. The XYZ limits use an exclusive upper bound. Tiles are keyed Z/Y/X. An inventory contains no prediction.

## 3. Supply the matching level-zero fields

**Option A — acquire the tiles from the registered endpoints.** Read [source notes](ATTRIBUTION.md) and [native endpoints](scans.md). CT is the measured intensity volume. M7 is a separate surface prediction for the same acquisition. The first command is offline and estimates an upper bound before compression. The second contacts the open data host only for the registered headers and tile keys. This reveals the requested scan and region to the host. It never sends chart contents. The third rechecks local bytes offline.

```bash
python tiles.py "${site[@]}" --dest "$fields"
python tiles.py "${site[@]}" --dest "$fields" --fetch
python tiles.py "${site[@]}" --dest "$fields" --check
ct="$fields/ct"
m7="$fields/m7"
```

The helper pins the two native .zarray headers. It checks CT byte lengths and M7 decompression. New tile hashes are recorded at download time in receipt.json. The receipt can detect subsequent changes. It cannot establish the scientific correctness of the original download. A failed transfer leaves no published field folder. Do not substitute zero arrays.

**Option B — bring existing data.** Skip Option A and set ct and m7 to the two level-zero directories that directly contain their original .zarray files. For a manual partial download, follow the matching header URLs in scans.md, keep the .zarray names, and replace just the final .zarray in each URL by each relative path in that field's plan. Preserve the complete subdirectory tree beneath each level. Never mix predictions, CT scans or resolution levels. Keep the original headers byte-for-byte. Verify external tile provenance separately.

```bash
python surface.py "${site[@]}" --plan --ct "$ct" --m7 "$m7"
```

Both header_match fields should be true. The list covers a conservative box. An unused corner may be absent from a pre-existing cache. Every sample the estimator actually requests must exist. The optional downloader requires the entire planned box.

## 4. Export a separate proposal

```bash
python surface.py "${site[@]}" --ct "$ct" --m7 "$m7" --out "$out" --make-copy
```

Without --make-copy the local command writes a report alone. Read review.json first. A hold produces no proposed coordinates. Only if exported is positive, verify the output against the unchanged chart.

```bash
python surface.py --chart "$chart" --verify "$out"
```

For the practice runs expect 36 proposed and 23,834 known unchanged on 1447, or 115 proposed and 100,817 known unchanged on 0814. Both have zero accepted positions. They are previously examined natural gaps. The larger case showed substantial disagreement between estimates in prior work. Ground truth is unavailable for both.

## 5. Inspect the proposal

Open review.html inside your output directory with a browser. Compare the surface to the raw and marked native slices. Follow both joins through neighboring planes. Check for competing layers. In VC3D use a separate working project with matching native volume registration. Import candidate.tifxyz separately from the original. The mask filled_for_review.tif and table filled.csv identify the proposals. Keep the validation status and warnings with the copy. Independent manual, software and AI-assisted checks can help. Never merge on the basis of this export alone.

## What if the run stops?

| Symptom | Action |
| --- | --- |
| No suitable gap or incomplete rim | Inspect the chart bounds, shape, missing neighbors, three surrounding rings and exclusions. Use a supported area. |
| Unknown origin or wrong scan | Repeat the listing with the same exclusion mask. Check the acquisition and exact row then column. |
| Missing native samples | Run the plan with both local roots. Check level, headers and the reported Z/Y/X keys. |
| Download fails or the receipt changes | Check network access, free space and the upstream data version. Obtain a clean verified copy in a fresh folder. |
| Output already exists | Pick a new sibling folder outside all inputs. Keep earlier work intact. |
| Held or layer warning | Read review.json and any CHECK_LAYER.txt. Inspect weak evidence, discontinuities and nearby surfaces. Keep the checks in place. |
| Verification fails | Set that copy aside. Check all originals and masks, then rerun into a new folder. |
| Empty phone preview | Open the local review page in a full browser. The static pictures also work with scripts off. |
