# Reproduction levels

## Level 1: Numerical analysis from saved records

See the root README. This workflow needs no GPU or dataset download. The original analysis uses 10,000 paired cluster-bootstrap draws with seed 42. Positive differences favor the second comparator. Expected CSVs are in `statistical_analysis/results/`. The analysis does not recompute AP or tracking metrics from original detections/trajectories.

## Level 2: Frozen implementation and full evaluation (prerequisites pending)

Use official BDD100K and UA-DETRAC distribution channels subject to their access terms. Preserve the original dataset preparation and split conventions; the UA-DETRAC XML and MAT annotations and JPEG frames are required. The historical runtime environment used Python 3.10.11, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.131, NumPy 2.2.6 and pandas 2.2.3. Environment files are historical inputs, not a verified portable installation recipe. Additional evaluator dependencies and environment-specific paths require review.

For TRSR-09 use the frozen validation manifest and models under `experiments/milestone_trsr/TRSR_09_Frozen_Validation/`. TRSR-10 is the cross-detector replication. TRSR-11 and TRSR-12 replay cached detections; TRSR-12 R2 also requires the R1 YOLO11s track artifacts. TRSR-13 requires checkpoints and cached detections for parity checks. The raw JSONL/NPZ artifacts are excluded from this initial candidate. The original runners expect specific paths and hashes. Full replay cannot be performed from this repository alone; do not claim otherwise. Inspect the individual runner help and protocol after the prerequisites are available. Do not overwrite original result directories.

Historical CTTA scripts and controls are retained for audit, including draft versions. The definitive evidence selection and runnable entrypoints for the paper must be finalized after methodology consolidation.
