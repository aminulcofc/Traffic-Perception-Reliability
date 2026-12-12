# Traffic Perception Reliability

**Private release candidate — not approved for public distribution.**

Research associated with the master's thesis *Deep Learning Framework for Real-Time Traffic Detection and Intelligent Transportation Systems*.

This repository investigates domain-shift effects on traffic object detection, multi-object tracking, downstream visible car/bus counts, and computational performance. It preserves both positive and negative results. YOLO11s and YOLOv8s are the frozen comparative detectors; PerClassByteTrack is the tracking reference. A superior new adaptation or calibration algorithm has not been established.

## Reproduce the reported statistical analysis (CPU)

From the repository root, install the statistical dependencies in a separate environment and execute:

```powershell
python -m pip install -r requirements-statistical.txt
python statistical_analysis/FRC01_analysis.py statistical_analysis/inputs reproduced_results
```

Use a new output directory. The analysis recalculates counting error, paired sequence/prefix-cluster bootstrap comparisons, diagnostic totals, and pooled runtime metrics. AP and MOT metrics are inherited from the saved evaluator outputs rather than recomputed. Expected results are under `statistical_analysis/results/`. See `docs/REPRODUCTION.md` for the scope and missing prerequisites of full replay.

## Organization

- `src/`, `scripts/`, `configs/`: frozen source and historical investigation scripts; some historical scripts are drafts, not production entrypoints.
- `experiments/`: selected numerical results, protocols and calibration parameters in their original relative layout; not a complete copy of every historical artifact.
- `statistical_analysis/`: standalone numerical analysis and supporting inputs.
- `docs/`: reproduction scope, checkpoint hashes, release review and frozen source manifest.

## Evidence scope

The primary development-fitted calibration failed its independent Test-40 gate. Tracking shows modest positive secondary counting improvements. The test population was already exposed for subsequent analyses; identifier-prefix groups are not verified camera identities. The runtime benchmark covers three fixed sequences on one RTX 3050 Ti laptop, excludes capture/display/network/output writes, and does not establish a hard real-time guarantee. Counts represent visible eligible cars and buses, not traffic flow or unique crossing counts.

## Availability and release conditions

Raw datasets, model weights, raw prediction/track caches and serialized models are not included in this candidate. Full replay is not yet established. Publication requires review of all source and metadata, redistribution rights, checkpoint access, and documentation. No license is assigned pending author and third-party licensing review. Do not distribute this candidate publicly before those checks.
