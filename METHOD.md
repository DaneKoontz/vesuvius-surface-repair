# How a proposal is made

A tifxyz chart samples a sheet at points on a rectangular grid. Most neighboring grid entries follow one continuous piece of papyrus. An enclosed region of missing entries breaks that continuity. A smooth interpolation can pass through a neighboring layer even if its outline fits the gap.

## The local calculation

1. Read the source grid and any exclusions. Reject unsupported acquisitions and unresolved masks. Locate a single four-connected gap by the top-left corner of its bounding box. Check the three surrounding rings and the required level-zero tile range.
2. Form a smooth bending estimate anchored to known neighbors. Sample CT and a registered surface response (M7) along local profiles. Test continuation at the boundary by temporarily hiding part of the known edge. The fit uses geometry, signal and disagreement between candidate surfaces. M7 can share errors with the tracing.
3. For **12–91** positions, R33 uses the edge test to adjust the estimated curvature. For **92–146**, R26B uses its original inner two rings, with the third ring required at entry. It limits movement along and across the surface and reduces corrections when evidence points to competing layers. The size rule was fixed before scoring.
4. Check unchanged anchors, surface geometry and signal support. A hold never triggers a less restrictive export. The reviewer verifies float32 serialization against the original, keeps an explicit mask of every addition and records warnings. No proposal is automatically accepted.

See [the dispatch code](engine/engine34.py), [curvature correction](engine/curve34.py), [ambiguity guard](engine/guard26b.py) and [export checks](review_copy.py). File suffixes identify the variants used in the experiment.

## Fitted parameters

The repository contains every coefficient used for inference. These three files predate the 91-gap study. The counts below describe development inputs. Different stages can draw on related tracings, so their counts should be read separately.

| File | Purpose | Development inputs |
| --- | --- | --- |
| [review.json](coefficients/review.json) | Logistic score from 20 standardized features, fitted to point errors above four voxels | 28 masked locations, 2,976 positions on PHerc. 1203 |
| [policy.json](coefficients/policy.json) | Fixed 80th percentile of the development priority statistic, 3.673444921384173 | 35 gaps, 4,138 positions on 1203 (18 gaps), 1447 (16) and 0800 (1) |
| [locked.json](coefficients/locked.json) | Normal and tangential corrections and a ranking model, with the 54 development IDs | 6,352 positions on 0139 (17 gaps), 1447 (16), 0814 (12) and 1203 (9) |

All three derive from this project's fitting or calibration. The M7 fields are external inputs. There is no bundled M7 network, ink reader or third-party checkpoint. [SHA256SUMS](SHA256SUMS) records the exact files. The release reproduces inference and scoring. Retraining from the original development material is outside this package.

[history.json](history.json) records 285 control fingerprints and 127 small natural-gap records, plus source checks and warnings. These help keep study controls out of the export path and retain known cautions. No control coordinates are stored there. The [replay tool](REPLAY.md) applies the original test masks, checks decisions and prediction digests, and has no export option.

## Interpreting a preview

A preview means the screening rules allowed a research copy. It can still follow the wrong layer. Inspect surface texture and the same CT sections, both edges of the join and nearby tracings. Independent human or software checks, including AI-assisted review, can help. Keep the source unchanged and do not use an unverified proposal as ground truth.
