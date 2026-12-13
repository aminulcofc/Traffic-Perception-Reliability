# Traffic Perception Reliability

Research implementation and reproducibility evidence for:

**Beyond Detection Accuracy: Reliable Real-Time Infrastructure-Based Traffic Perception Under Domain Shift**

This research is associated with the master's thesis:

*Deep Learning Framework for Real-Time Traffic Detection and Intelligent Transportation Systems*

Nanjing University of Aeronautics and Astronautics (NUAA), China.

## Overview

Reliable infrastructure-based traffic perception requires more than accurate object detection. Detection performance, temporal tracking consistency, downstream vehicle-counting accuracy and computational efficiency must be evaluated jointly.

This repository presents a controlled empirical investigation of these relationships under domain shift, using BDD100K and UA-DETRAC, two comparative YOLO detectors, and a common tracking reference.

The repository preserves the experimental implementation, selected protocols, numerical results, diagnostic evidence and statistical analysis supporting the study.

## Research contributions

- Evaluation of traffic detection robustness across environmental domain partitions.
- Controlled investigation of continual test-time adaptation and its downstream performance implications.
- Analysis of the transferability of development-fitted vehicle-count calibration.
- Error decomposition across detection, counting, occupancy and evaluation conventions.
- Matched comparison of YOLO11s and YOLOv8s with and without temporal tracking.
- Paired cluster-bootstrap analysis of downstream counting performance.
- Measurement of latency, throughput and computational trade-offs on resource-constrained hardware.

Both positive and negative findings are retained to support transparent scientific interpretation.

## Research framework

The principal evaluation workflow is:

```mermaid
flowchart TD
    A[Traffic video and image data] --> B[Frozen YOLO detector]
    B --> C[Detection evaluation]
    B --> D[Direct vehicle counting]
    B --> E[Per-class ByteTrack]
    E --> F[Tracking evaluation]
    E --> G[Tracked vehicle counting]
    D --> H[Measurement reliability analysis]
    G --> H
    C --> I[Integrated performance assessment]
    F --> I
    H --> I
    J[Runtime benchmarking] --> I
```

The framework evaluates detection, tracking, visible-vehicle counting and runtime as related but distinct operational objectives.

## Selected empirical findings

The following results summarize the integrated evaluation on the official UA-DETRAC Test-40 population.

| Detector | mAP50-95 | HOTA | IDF1 | Direct count MAE | Tracked count MAE | Tracked FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.2796 | 0.4513 | 0.5617 | 3.7968 | 3.6714 | 50.85 |
| YOLOv8s | 0.2659 | 0.4493 | 0.5552 | 3.3346 | 3.2117 | 59.71 |

Detection, tracking and counting results cover 40 test sequences and 56,167 evaluated frames per detector.

Runtime values come from a separate three-sequence benchmark on an NVIDIA RTX 3050 Ti Laptop GPU and are not measurements across the entire Test-40 population.

### Main observations

- The detector with higher detection AP did not necessarily achieve lower downstream counting error.
- Tracking reduced visible-vehicle counting MAE by approximately 3.30% for YOLO11s and 3.69% for YOLOv8s.
- The development-fitted monotonic calibration did not satisfy its independent Test-40 acceptance criteria.
- Diagnostic analyses identified substantial differences in occupancy, recall and signed counting bias across development and test populations.
- Runtime measurements expose practical trade-offs between detection, tracking and downstream measurement quality.

The cross-detector counting ranking is descriptive and is not robustly established across all cluster-bootstrap analyses.

The subsequent tracking and diagnostic comparisons are secondary analyses of an already exposed test population.

## Repository structure

```text
Traffic-Perception-Reliability/
|-- configs/
|-- src/
|-- scripts/
|-- experiments/
|-- statistical_analysis/
|   |-- FRC01_analysis.py
|   |-- inputs/
|   |-- results/
|-- docs/
|   |-- REPRODUCTION.md
|   |-- CHECKPOINTS.md
|   |-- frozen_source_manifest.csv
|-- requirements_local.txt
|-- requirements-statistical.txt
|-- README.md
```

The repository contains selected research artifacts rather than a complete copy of the original experimental workspace.

Historical experiment scripts include exploratory implementations, alternative approaches and draft runners retained for research provenance. They should not all be interpreted as recommended production entrypoints.

## Quick start: reproduce the statistical evidence

The standalone numerical-analysis workflow requires no GPU, model weights or original traffic images.

Clone the repository:

```bash
git clone https://github.com/aminulcofc/Traffic-Perception-Reliability.git
cd Traffic-Perception-Reliability
```

Create a dedicated Python environment. Python 3.10 is recommended to match the historical research environment.

Install the dependencies:

```bash
python -m pip install -r requirements-statistical.txt
```

For a closer match to the original numerical environment, NumPy 2.2.6 and pandas 2.2.3 were used in the research workspace.

Run the numerical analysis:

```bash
python statistical_analysis/FRC01_analysis.py statistical_analysis/inputs reproduced_results
```

The output directory must not already exist.

### Generated outputs

- `integrated_results.csv`
- `paired_comparisons.csv`
- `sequence_effects.csv`
- `diagnostic_summary.csv`
- `audit.json`

Reference outputs are preserved in `statistical_analysis/results/`.

This workflow recalculates counting errors, paired cluster-bootstrap comparisons, diagnostic consistency checks and pooled runtime statistics from saved numerical records.

Detection AP and multi-object tracking metrics are inherited from the original evaluator outputs; they are not independently recalculated by this workflow.

See [Reproduction documentation](docs/REPRODUCTION.md) for details.

## Experimental evidence and integrity

The original frozen-source manifest identifies 510 research artifacts by relative path, byte size and SHA-256 fingerprint.

All 510 manifest-listed files were verified against their original fingerprints in the working directory and committed Git snapshot on 13 December 2026.

Verified frozen research commit:

[`daea0dbbf08a6cdc8fef61ea4cff7c378b00e37f`](https://github.com/aminulcofc/Traffic-Perception-Reliability/tree/daea0dbbf08a6cdc8fef61ea4cff7c378b00e37f)

Documentation and release metadata may be maintained separately without modifying the frozen experimental evidence.

## Datasets and checkpoint dependencies

The source detectors use BDD100K. The vehicle-counting study uses UA-DETRAC.
See [Dataset access, citations and reuse](docs/DATASETS.md) for the source
papers, required inputs, evaluation population and rights information.

Original datasets must be obtained through their authorized distribution channels and used subject to the applicable terms.

Raw datasets, detector weights, full prediction and track caches, and serialized calibration models are not included in this repository.

The original detector checkpoint identifiers and SHA-256 fingerprints are documented in [CHECKPOINTS.md](docs/CHECKPOINTS.md).

Complete detector-level and tracking-level replay requires additional artifacts and environment preparation. Full end-to-end reproduction from this repository alone has not been established.

## Scope and limitations

- Vehicle counts represent frame-level visible eligible cars and buses, not unique vehicle crossings or traffic flow.
- Sequence-identifier prefix groups are clustering proxies rather than verified physical camera identities.
- The official test population was exposed before subsequent secondary analyses.
- The runtime benchmark excludes live video capture, display, network communication and result-writing overhead.
- Measured throughput does not establish a hard real-time deadline guarantee.
- A superior new adaptation or calibration algorithm is not claimed.

## Aggregate data and exploratory UAVDT extension

[Zenodo dataset v1.0.0](https://doi.org/10.5281/zenodo.25147329) covers the
original ten tables. Its software link identifies the pre-licensing snapshot.
[UAVDT dataset v1.0.0](https://doi.org/10.5281/zenodo.25164777) contains
Tables S11–S14 and 120 sequence summaries for paired resampling.
Both datasets are available under CC BY 4.0.

The exploratory comparison covers 20 aerial sequences per detector, with
16,580 scored frames out of 16,592. Prior test exposure is unknown. Both
95% paired sequence intervals for the change in mean absolute count error
with tracking include zero. These within-dataset intervals do not establish
equivalence or a difference between benchmarks.

To check the extension, extract the companion UAVDT_EXT01_v1.0.0.zip and run
`python scripts/verify_uavdt.py PATH_TO_EXTRACTED_DATA` with Python 3, NumPy
and pandas. The script checks aggregate sequence and occupancy errors and
uses 10,000 paired sequence resamples (seed 42). It does not run detectors.
The original frozen analysis remains unchanged. The UAVDT benchmark is
described by [Du et al., ECCV 2018](https://doi.org/10.1007/978-3-030-01249-6_23).
Obtain source data separately under the provider's applicable terms.

## Citation and licensing

This repository accompanies an unpublished research manuscript.

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

See [Licensing status](docs/LICENSING.md) and [Third-party notices](docs/THIRD_PARTY_NOTICES.md) for the current release conditions.

Original project software is free to use under the [GNU AGPL v3](LICENSE)
(AGPL-3.0-only). See [scope and exclusions](docs/LICENSING.md).
This software license excludes datasets, numerical records, model weights
and manuscript materials.

Third-party software and datasets remain subject to their respective licenses and access conditions.

Public availability of this repository should not be interpreted as unrestricted permission to redistribute or relicense its contents.
