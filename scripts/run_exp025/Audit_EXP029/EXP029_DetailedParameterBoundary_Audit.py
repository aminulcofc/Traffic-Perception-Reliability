from pathlib import Path
import hashlib
import json

import torch


# ============================================================
# EXP-029
# Detailed Parameter Boundary Audit
#
# Purpose:
# Verify EXP-025 update boundary:
#
# Allowed:
#   - model.22 (Neck)
#   - model.23.cv3 (Detect head cv3)
#
# Forbidden:
#   - Backbone
#   - Other modules
#
# ============================================================


SOURCE = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt"
)


ADAPTED = Path(
    r"experiments\milestone_3A_ctta\development\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3\EXP-025_ReliabilityFeatureConsistency_NeckCV3_clean_fp32.pt"
)


OUTPUT = Path(
    r"experiments\milestone_3A_ctta\development\EXP-029_EXP025_DetailedParameterBoundary_Audit"
)


RESULT_JSON = OUTPUT / "EXP029_parameter_boundary_audit.json"


EXPECTED_SOURCE_HASH = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)


EXPECTED_ADAPTED_HASH = (
    "CA9EBCFB05BA5612DA68D30B02F55002638426E8A8AC9D72DC51F80148995E90"
)


# ============================================================
# SHA256
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()


# ============================================================
# Load state dict
# ============================================================

def load_state_dict(path):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(ckpt, dict):

        if "model" in ckpt:

            model = ckpt["model"]

            return model.state_dict()

        if "state_dict" in ckpt:

            return ckpt["state_dict"]


    raise RuntimeError(
        "Cannot locate state_dict"
    )


# ============================================================
# Parameter comparison
# ============================================================

def compare(source, adapted):

    changed = []

    total_delta = 0.0

    max_delta = 0.0


    for name in source:

        if name not in adapted:
            continue


        delta = torch.sum(
            torch.abs(
                source[name]
                -
                adapted[name]
            )
        ).item()


        if delta > 1e-12:

            changed.append(
                {
                    "name": name,
                    "delta": delta
                }
            )


            total_delta += delta


            max_delta = max(
                max_delta,
                torch.max(
                    torch.abs(
                        source[name]
                        -
                        adapted[name]
                    )
                ).item()
            )


    return changed, total_delta, max_delta



def classify(name):

    if "model.22" in name:

        return "neck_model_22"


    if "model.23.cv3" in name:

        return "detect_cv3"


    return "forbidden"



# ============================================================
# Main
# ============================================================

def main():

    print(
        "EXP-029 DETAILED PARAMETER BOUNDARY AUDIT"
    )

    print(
        "=========================================="
    )


    if OUTPUT.exists():

        raise RuntimeError(
            "Output folder already exists."
        )


    OUTPUT.mkdir(
        parents=True
    )


    source_hash = sha256(SOURCE)

    adapted_hash = sha256(ADAPTED)


    print()
    print("SOURCE SHA256:")
    print(source_hash)

    print()
    print("ADAPTED SHA256:")
    print(adapted_hash)


    if source_hash != EXPECTED_SOURCE_HASH:

        raise RuntimeError(
            "Source hash mismatch."
        )


    if adapted_hash != EXPECTED_ADAPTED_HASH:

        raise RuntimeError(
            "Adapted hash mismatch."
        )


    print()
    print("Loading checkpoints...")


    source_state = load_state_dict(
        SOURCE
    )

    adapted_state = load_state_dict(
        ADAPTED
    )


    print("Loaded.")


    changed, total_delta, max_delta = compare(
        source_state,
        adapted_state
    )


    summary = {

        "neck_model_22": [],

        "detect_cv3": [],

        "forbidden": []

    }


    for item in changed:

        group = classify(
            item["name"]
        )

        summary[group].append(
            item
        )


    print()
    print("# AUDIT RESULT")
    print()


    print(
        "Changed tensors:",
        len(changed)
    )


    print(
        "Total delta:",
        total_delta
    )


    print(
        "Maximum tensor delta:",
        max_delta
    )


    print()

    print(
        "Neck model.22:",
        len(summary["neck_model_22"])
    )


    print(
        "Detect cv3:",
        len(summary["detect_cv3"])
    )


    print(
        "Forbidden:",
        len(summary["forbidden"])
    )


    if summary["forbidden"]:

        print()

        print(
            "FORBIDDEN PARAMETER CHANGES:"
        )

        for x in summary["forbidden"][:20]:

            print(
                x["name"],
                x["delta"]
            )


        raise RuntimeError(
            "Forbidden parameters changed."
        )


    result = {

        "source_checkpoint": str(SOURCE),

        "adapted_checkpoint": str(ADAPTED),

        "source_sha256": source_hash,

        "adapted_sha256": adapted_hash,

        "changed_tensor_count": len(changed),

        "total_absolute_delta": total_delta,

        "maximum_tensor_delta": max_delta,

        "neck_model_22_changed": len(summary["neck_model_22"]),

        "detect_cv3_changed": len(summary["detect_cv3"]),

        "forbidden_changed": len(summary["forbidden"])

    }


    RESULT_JSON.write_text(

        json.dumps(
            result,
            indent=2
        ),

        encoding="utf-8"

    )


    print()

    print(
        "EXP-029 COMPLETE"
    )

    print(
        "Saved:",
        RESULT_JSON
    )



if __name__ == "__main__":

    main()