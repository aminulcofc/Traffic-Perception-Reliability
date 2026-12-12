# FRC-01 statistical evidence freeze

Scope: secondary/post-hoc analysis of exposed UA-DETRAC Test-40. No new inference, fitting or model selection. Positive effect denotes lower MAE. Paired frame-weighted bootstrap resamples whole sequences or three-digit identifier prefixes, 10,000 draws, seed 42. Prefixes are not verified camera IDs.

## Findings

- YOLO11s tracked vs direct: MAE 3.796802 -> 3.671355; relative improvement 3.3040%; sequence 95% CI [0.06957074138893905, 0.18940210858874018]; group 95% CI [0.06949291284304855, 0.207663050038643]; improved 32/40 sequences, 8/8 groups.
- YOLOv8s tracked vs direct: MAE 3.334556 -> 3.211672; relative improvement 3.6852%; sequence 95% CI [0.032362459483857624, 0.20664090137728314]; group 95% CI [0.03838890336025007, 0.2626711725667931]; improved 30/40 sequences, 8/8 groups.
- YOLOv8s vs YOLO11s tracked: MAE 3.671355 -> 3.211672; relative improvement 12.5208%; sequence 95% CI [0.0020357271712784027, 0.9514536202112063]; group 95% CI [-0.30236189732578567, 1.0394963974782347]; improved 24/40 sequences, 6/8 groups.
- YOLOv8s vs YOLO11s direct: MAE 3.796802 -> 3.334556; relative improvement 12.1746%; sequence 95% CI [-0.017134451196208406, 0.999891882937094]; group 95% CI [-0.3339196894334587, 0.9890798558991294]; improved 23/40 sequences, 6/8 groups.
- YOLO11s monotonic vs direct: MAE 3.796802 -> 4.207773; relative improvement -10.8241%; sequence 95% CI [-0.8755536410953851, 0.04344915144546159]; group 95% CI [-1.236225536204679, 0.5296616168766813]; improved 16/40 sequences, 4/8 groups.
- YOLOv8s monotonic vs direct: MAE 3.334556 -> 3.681735; relative improvement -10.4115%; sequence 95% CI [-0.9420474920372277, 0.25741165731977894]; group 95% CI [-1.0660615723883144, 0.8887622783519793]; improved 16/40 sequences, 5/8 groups.

## Interpretation
Tracking improvements are modest and positive across both resampling schemes including 97.5% intervals. This is secondary evidence, not a novel tracking method. Cross-detector superiority is not robust across cluster schemes. Calibration failed its original frozen gate; intervals include zero, so population-level deterioration is not established. The thesis may emphasize controlled empirical findings and an integrated reference system. Publication novelty requires a separate literature review.

## Audit scope and missing evidence
Counting, runtime aggregation and diagnostic totals were independently recalculated; AP and MOT metrics are inherited from TRSR-12. Full raw predictions, tracking NPZ, MAT/XML annotations, model weights, local resume_provenance.json and testmat_routing.json are not included. This archive is not a complete end-to-end reproduction package. Original test gate and all failures must be retained. The initial analysis attempt hit pandas gt method collision, corrected with bracket indexing and rerun successfully.

## Reproduce
Python with NumPy and pandas: python FRC01_analysis.py inputs reproduced_results
The output directory must not already exist. Original upload filenames are retained in inputs.
