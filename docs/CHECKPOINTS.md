# Frozen Checkpoint Dependencies

The detector checkpoints used in the research are retained in the original private research archive.

Model weights are not distributed in this public repository.

## Checkpoint identifiers

| Detector | Expected repository-relative path | SHA-256 |
|---|---|---|
| YOLO11s | `experiments/EXP-001_YOLO11s_D0_ClearDay_Train/weights/best.pt` | `d870eb51efb7815fe73f4169924134cce5af12bd5714f605af519c01dd28ba4a` |
| YOLOv8s | `experiments/EXP-008_YOLOv8s_D0_ClearDay_TrainEval/weights/best.pt` | `1ef51a0156be6f834dcab8441be7267cbb1ce9296c5f3d033db9e60c5f4574bc` |

## Integrity verification

After obtaining an authorized checkpoint copy, calculate its SHA-256 fingerprint and compare it with the corresponding value above.

Windows PowerShell example:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "path/to/best.pt"
```

Linux example:

```bash
sha256sum path/to/best.pt
```

A matching fingerprint establishes byte-level identity with the identified frozen checkpoint.

## Availability and reproduction limitations

The recorded hashes identify the original checkpoints but do not provide access to them.

Generic pretrained weights or newly trained models must not be treated as exact replacements.

Authorized checkpoint distribution or independently validated checkpoint reconstruction remains necessary for exact detector-level replay.

The numerical reproduction workflow described in [REPRODUCTION.md](REPRODUCTION.md) does not require detector checkpoints.

Any future distribution of model artifacts must respect the applicable software, dataset, model and ownership conditions.
