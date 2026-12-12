# Traffic Perception Reliability — statistical evidence release candidate

This is a staging package for author review, not a complete public release. It supports the empirical analysis of visible car/bus counts, tracking and runtime on UA-DETRAC under population shift. The full thesis title is Deep Learning Framework for Real-Time Traffic Detection and Intelligent Transportation Systems.

## Reproduce the statistical analysis (CPU)

From the repository root, with Python, NumPy and pandas installed:

```sh
python statistical_analysis/FRC01_analysis.py statistical_analysis/inputs reproduced_results
```

Use a new output directory. Compare the resulting CSVs and audit JSON with `statistical_analysis/results/`. See the original analysis documentation there for exact definitions. The script recalculates count errors, paired bootstrap effects, diagnostic totals and pooled runtime metrics; it does not independently recompute AP or tracking metrics from raw detections.

## Scope and limitations

The official Test-40 population had already been exposed before these secondary analyses. Prefix clusters are proxies, not verified camera identities. The primary calibration gate failed. Tracking improvements are secondary, modest and positive. Runtime results are from three fixed sequences on one laptop, not live camera deployment. Visible vehicle counts are not flow, unique crossings or all vehicle classes.

## Before public release

Add the reviewed frozen implementation, dataset access/setup instructions, split manifests, checkpoint access or authorized weights, full experimental reproduction commands, and approved citation and license metadata. No raw datasets, checkpoint weights, private archive, credentials, reviewer correspondence or signed proposal are included here. Verify redistribution permissions for derived evaluation records and code before publication. Two protocol JSON files have local environment paths replaced; their numerical parameters and recorded dependency hashes are preserved. The original private archive is unchanged. The original protocol file hashes do not apply to the redacted copies.

Do not claim full end-to-end reproducibility until the required implementation and dependencies have been made accessible and tested. Do not cite a public repository URL until it exists and has been checked without authentication.
