# Evidence for local surface completion

The study simulated gaps in existing papyrus tracings at locations where reference coordinates were available. The estimators received the surrounding grid and native data with the target positions hidden. The references can themselves contain mistakes. These scores measure agreement with those tracings. They cannot establish which physical layer a natural repair follows.

## Methods

R33 handles 12–91 positions. R26B handles 92–146. The program screens local geometry, required context and CT support before exporting a review copy. A preview stays unapproved. The methods and review decisions were frozen before the original scoring. The comparison across crop sizes reused that same panel.

The comparator was VC3D b9f18a7 --inpaint with native pitch, three visible rings, padding 16, seed 1, one thread and normals from CT and M7. The original crop margin was 48 voxels. Two further runs used 32 and 88 voxels. Only the planned margin varied in this comparison. The results address local completion under these conditions. They cannot rank complete unwrapping systems.

## Recalculate the table

Run `python3.12 score.py`. It uses only the standard library. The script verifies [the distance distributions](point_errors.csv) against all 91 [case means and decisions](gap_errors.csv). Ranks sort the scalar distances independently for each method in each gap. Equal ranks do not identify the same physical point. No grid coordinates appear in either table. A blank indicates that the comparator lacked a complete input box. For each method, each row's error is the mean Euclidean distance of the hidden positions in native voxels. Average gaps within each scan. Average those scan means equally. The relative reduction is 100 × (1 − estimate / comparator). A win is lower mean error within a gap, with a tie tolerance of 1e-9 voxels.

| Reference on the same 61 previews | Estimate | Reference | Reduction | Wins / losses |
| --- | ---: | ---: | ---: | ---: |
| VC3D · 32 voxels | 1.4861 | 1.9453 | 23.6% | 48 / 13 |
| VC3D · 48 voxels | 1.4861 | 1.9840 | 25.1% | 52 / 9 |
| VC3D · 88 voxels | 1.4861 | 1.9829 | 25.1% | 51 / 10 |
| Smooth bending | 1.4861 | 2.1763 | 31.7% | 54 / 7 |

These comparisons use the same preview set and the same references. The other two margins test sensitivity. Surface Repair won at all three margins in 48 cases. VC3D won at all three in nine. Four changed direction.

| Scan | Previews / attempted | Estimate | VC3D 48 | Reduction | Wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 0814 | 16 / 27 | 1.7543 | 2.0674 | 15.1% | 12 / 4 |
| PHerc. 1203 | 26 / 32 | 1.4341 | 2.2954 | 37.5% | 23 / 3 |
| PHerc. 1447 | 19 / 32 | 1.2698 | 1.5892 | 20.1% | 17 / 2 |

The same 61 previews can also be grouped by source or by size. Each row averages the represented scans equally. The two splits overlap.

| Group | Gaps | Estimate | VC3D 48 | Reduction | Wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native charts | 16 | 0.9256 | 1.5299 | 39.5% | 14 / 2 |
| ATLAS patches | 45 | 1.5262 | 1.9274 | 20.8% | 38 / 7 |
| Small gaps, R33 | 28 | 1.2622 | 1.5146 | 16.7% | 20 / 8 |
| Large gaps, R26B | 33 | 1.6922 | 2.4026 | 29.6% | 32 / 1 |

The 48-voxel VC3D run was closer on A010, A012, C007, C010, C011, C012, C014, C032 and C039. C014 was the largest loss. C019 was the median paired difference. A011 was the largest gain. On C043 the difference was less than 0.005 voxels. The estimator had zero errors above 12 voxels among the 4,712 preview points versus 29 for the reference run. Its highest preview error was 11.984 voxels. A sample maximum offers no guarantee about a new case.

[Replay instructions](REPLAY.md) explain how to reconstruct inputs from their original sources and run Surface Repair and bending. Re-running VC3D would require the external program and original experiment harness. The VC3D values here are recorded distances.

## Study design

The team fixed the size rule and guards before scoring. It excluded known prior test footprints, required at least 500 native voxels between registered centers within each scan and saved predictions before comparing with the hidden coordinates. The holes reuse observed shapes at different locations. The test was internal. No completely new scan entered it.

Cases beginning with A are chart families with no recorded earlier prediction, control or direct cross-chart test. B represents previously used families. C identifies 48 spatially separate ATLAS patches. D is a supplemental search on 0814. Chart families can share ancestry. The independent-family check below counts only A. See the [source index](gap_sources.csv).

## Coverage and scope

* The study masked 6,598 positions across 91 gaps. Of those, 4,712 positions across 61 gaps qualified for inspection. Coverage was 16 of 43 native cases and 45 of 48 ATLAS cases. The other 30 gaps included 21 with weak CT support, seven with a discontinuity elsewhere in the chart and two review threshold holds.
* No 0500P2 case qualified for the validation panel. A supported input format is distinct from demonstrated performance for that scan.
* Across all 90 complete pairs including withheld estimates the reduction was 63.9%. Five held differences on PHerc. 1447 accounted for much of that number. Removing the five largest absolute differences leaves 37.9%. VC3D reported many unsupported positions there. Their cause remains unresolved.
* A014 lacked a complete VC3D box at all three margins. B024 was also missing at 88 voxels. The two cases were held.
* The planned minimum for previously unseen chart families was 16 per size across at least three scans and at least one preview per represented scan. We obtained ten small and seven large across two scans. All four such cases on 1447 were held. The minimum was missed. The small estimator also averaged 2.9% higher error than its predecessor on 47 small controls, with 25 wins and 22 losses. That comparison uses the separate predecessor run.

## Natural gaps and export behavior

In a separate inventory of **127 natural small gaps**, 65 qualified for a review copy containing 2,097 proposed positions in total. Of 62 holds, 29 had weak CT support, 23 reached a review threshold and 10 involved chart contact. The tested set was selected for workflow development. It cannot estimate coverage across all scrolls. The previous small-gap version cleared the same locations.

| Scan | Attempted | Previews | Held |
| --- | ---: | ---: | ---: |
| 0814 | 104 | 46 | 58 |
| 1447 | 19 | 15 | 4 |
| 0500P2 | 4 | 4 | 0 |

Browse the [complete 127-case ledger](natural_gaps.csv) for reasons and warnings. N012 illustrates a 25-point preview, F002 a hold, F061 a competing surface and N033 a nearby control failure. S036 is another name for F001. H13 and L115 demonstrate the large-gap path separately. These examples are outside the accuracy comparison. No accepted natural repair, ink or text recovery is claimed.
