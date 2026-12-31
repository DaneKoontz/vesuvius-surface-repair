# Attribution and license scope

Dane Koontz (DaneKoontz) directed the project, set the research goals, selected the deployment policy and performed the Windows viewer check. OpenAI ChatGPT provided substantial assistance with experimental design, implementation, analysis, tests, documentation and packaging. This independent work has no implied endorsement from Vesuvius Challenge or the cited contributors.

## Original work and outside material

[MIT](LICENSE) covers the original software, supporting documentation and project contributions to the fitted parameters, to the extent the author can grant those rights. This license does not relicense third-party material or override upstream terms. For machine-readable citation information see [CITATION.cff](CITATION.cff).

The software ships with mathematical coefficients, source identifiers, input checksums, test masks, chart indices, decisions and numerical measurements. ATLAS identifiers may encode patch centers. No CT blocks, M7 prediction tiles, original reference grids, predicted XYZ tables, external model weights or VC3D binaries are bundled. The [method notes](METHOD.md) document the fitted files. Before downloading or redistributing any inputs, derived images or charts, check the source terms for the specific asset and use.

## CT scans, native tracings and fields

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge. Credit also belongs to the scan providers, segmentation contributors and the original creators of the source tracings.

The [data portal](https://scrollprize.org/data#licenses) lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) by default, subject to asset-specific terms. Preserve required credit, links and change notices. Noncommercial restrictions can apply even when software is freely available. The corresponding dataset pages list these volumes.

| PHerc. | Registered volume | Role |
| --- | --- | --- |
| [0814](https://scrollprize.org/data_browser/PHerc0814) | 20250804134230 | Development, masked evaluation and examples |
| [1203](https://scrollprize.org/data_browser/PHerc1203) | 20250820131727 | Development and masked evaluation |
| [1447](https://scrollprize.org/data_browser/PHerc1447) | 20250521151220 | Development, masked evaluation and examples |
| [0500P2](https://scrollprize.org/data_browser/PHerc0500P2) | 20250820143440 | Field examples only in the reported comparison |
| [0139](https://scrollprize.org/data_browser/PHerc0139) | 20250728140407 | Earlier development |
| [0800](https://scrollprize.org/data_browser/PHerc0800) | 20250521135224 | Earlier calibration |

The study masked selected grid entries, fitted surfaces, sampled volumes, compared distances and generated review views. [Scan and field locations](scans.md) and [case sources](gap_sources.csv) identify the inputs. Source URLs and digests for the examples are in [examples/sources.json](examples/sources.json), [H13.json](H13.json) and [levels.json](levels.json). [replay_inputs.json](replay_inputs.json) stores relative data keys, mask shapes, file versions and test digests. [comparison_inputs.json](comparison_inputs.json) adds relative keys, checksums and VC3D verification digests for matched displays. Both use the Vesuvius Challenge open-data bucket in [replay.py](replay.py).

**M7.** Credit the Vesuvius Team, first place in the [Kaggle surface detection challenge](https://scrollprize.org/winners), and the Vesuvius Challenge team for the registered fields. See [the original solution](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) and [the M7 model card](https://huggingface.co/scrollprize/surface_m7_nnunet). The card lists Apache-2.0 for the model and defers to other terms specified by its authors. The software reads published fields. The model card does not supply a blanket license for CT or the distributed fields.

**ATLAS-15k.** Samir Lerognon (Qualzz20), [dataset card](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) and [study revision fabd0c5](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f). The pinned card specifies MIT for the surface dataset. The underlying CT has separate terms. The comparison samples 48 local patches at centered stride ten from shards 10, 13 and 16. Any redistribution of substantial dataset material must preserve its upstream notices. No ATLAS neural model or Parquet data ships here.

**VC3D.** ScrollPrize Villa contributors, [Volume Cartographer 3D b9f18a7](https://github.com/ScrollPrize/villa/commit/b9f18a78979dd63dc32fc779b5b2f9decb17f295). The unmodified program supplied the recorded inpainting baseline. Its viewer and rendering tools also supported interoperability checks. Its code, SDK and binaries are outside this distribution. The optional [comparison command](REPLAY.md#run-vc3d-on-the-same-inputs) runs a separately obtained copy. It produces local CT views. Check the applicable terms before redistributing these views.

**Dependencies.** Install [Python](https://docs.python.org/3/license.html), [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/), [Pillow](https://pillow.readthedocs.io/), [Matplotlib](https://matplotlib.org/), [C-Blosc](https://github.com/Blosc/c-blosc), [curl](https://curl.se/) and optionally [PyArrow](https://arrow.apache.org/docs/python/). Each retains its own license. No dependency distributions are bundled.
