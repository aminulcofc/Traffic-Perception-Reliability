# Third-Party Software and Dataset Notices

## Scope

This inventory identifies principal software dependencies,
external datasets and verified implementation relationships.

It is not an exhaustive software bill of materials or a
certification of licensing compliance.

Third-party components remain subject to their applicable
upstream license terms.

## Verified dependency metadata

The following versions and license descriptions were obtained
from installed package metadata in the historical research
environment on 13 December 2026.

| Component | Installed version | Reported license |
|---|---|---|
| Ultralytics | 8.4.131 | AGPL-3.0 |
| PyTorch | 2.11.0+cu128 | BSD-3-Clause |
| torchvision | 0.26.0+cu128 | BSD |
| NumPy | 2.2.6 | BSD |
| pandas | 2.2.3 | BSD-3-Clause |
| SciPy | 1.15.3 | BSD |
| OpenCV Python | 5.0.0.93 | Apache-2.0 |
| TrackEval | 1.3.0 | MIT |
| LAP | 0.5.13 | BSD-2-Clause |

Package metadata does not replace the complete applicable
license texts or bundled dependency notices.

## Ultralytics and ByteTrack

The research uses YOLO11s and YOLOv8s through Ultralytics.

The local implementation in
`scripts/run_exp035/tracking_adapter.py`
imports `Boxes` and `BYTETracker` from the installed
Ultralytics package.

The PerClassByteTrack wrapper maintains independent
class-specific tracker states, validates inputs and
standardizes outputs.

It verifies the installed Ultralytics version and
SHA-256 fingerprints of the BYTETracker source file
and bytetrack.yaml configuration.

The underlying ByteTrack algorithm is not claimed
as an original research contribution.

Resources:

- https://github.com/ultralytics/ultralytics
- https://www.ultralytics.com/license
- https://github.com/ifzhang/ByteTrack

Applicable AGPL obligations and any alternative
licensing arrangements must be respected.

## TrackEval

The local implementation in
`scripts/run_exp035/tracking_metrics.py`
imports HOTA, CLEAR, Identity and _BaseDataset
from the installed TrackEval package.

The research integration performs data preparation,
identity mapping, ignored-region filtering and
metric aggregation through TrackEval interfaces.

The implementation verifies TrackEval version 1.3.0
and expected source-file fingerprints.

The underlying tracking metrics are not claimed
as original research contributions.

Upstream resource:

https://github.com/JonathonLuiten/TrackEval

## Additional software resources

- https://github.com/pytorch/pytorch
- https://github.com/pytorch/vision
- https://github.com/numpy/numpy
- https://github.com/pandas-dev/pandas
- https://github.com/scipy/scipy
- https://github.com/opencv/opencv-python
- https://github.com/gatagat/lap

Applicable attribution and copyright notices must
be retained wherever required.

## External datasets

### BDD100K

- https://bdd-data.berkeley.edu/
- https://doc.bdd100k.com/license.html

### UA-DETRAC

The original benchmark data and evaluation metadata
must be obtained through authorized distribution
channels and used under their applicable terms.

Dataset access and redistribution permissions
must be respected.

## Research evidence

The repository contains selected numerical evidence
derived from experimental evaluation.

Raw datasets, detector checkpoints, full original
annotation collections, complete detection and
tracking caches and serialized calibration models
are not distributed.

Dataset-derived records are not automatically
relicensed under a software license.

## Review limitations

An automated inspection covered 159 tracked Python
files, with no parsing failures.

Targeted inspection identified direct integration
with external Ultralytics and TrackEval libraries.

These checks do not establish the complete copyright
provenance of every repository file.

This inventory does not replace mandatory upstream
license texts or notices and does not certify
redistribution compliance.

See [LICENSING.md](LICENSING.md).
