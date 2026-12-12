from pathlib import Path
import hashlib
import json

import torch
from ultralytics import YOLO


# ============================================================
# EXP-028
# EXP-025 Weight Delta Audit
#
# Compare:
# Source checkpoint (EXP-001)
# vs
# EXP-025 cleaned adapted checkpoint
#
# No training
# No modification
# Analysis only
# ============================================================


SOURCE = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)


ADAPTED = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3"
    r"\EXP-025_ReliabilityFeatureConsistency_NeckCV3_clean_fp32.pt"
)


OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-028_EXP025_WeightDelta_Audit"
)


RESULT_JSON = OUTPUT_DIR / "EXP028_weight_delta_audit.json"



def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()



def load_state_dict(path):

    model = YOLO(str(path))

    return model.model.state_dict()



def main():

    print("EXP-028 WEIGHT DELTA AUDIT")
    print("==========================")

    if OUTPUT_DIR.exists():

        raise RuntimeError(
            "Output folder already exists."
        )


    OUTPUT_DIR.mkdir(
        parents=True
    )


    print()
    print("Source:")
    print(SOURCE)

    print()
    print("Adapted:")
    print(ADAPTED)


    print()
    print("SHA256")

    print(
        "SOURCE:",
        sha256(SOURCE)
    )

    print(
        "ADAPTED:",
        sha256(ADAPTED)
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


    changed = []

    total_abs_delta = 0.0
    max_delta = 0.0


    module_delta = {}


    for name in source_state:


        if name not in adapted_state:
            continue


        delta = torch.abs(
            source_state[name]
            -
            adapted_state[name]
        )


        value = delta.sum().item()

        max_value = delta.max().item()


        if value > 0:

            changed.append(name)


            total_abs_delta += value


            if max_value > max_delta:
                max_delta = max_value


            module = name.split(".")[0]

            if module not in module_delta:
                module_delta[module] = 0.0

            module_delta[module] += value



    print()
    print("AUDIT RESULT")
    print("============")

    print(
        "Changed tensors:",
        len(changed)
    )

    print(
        "Total absolute delta:",
        total_abs_delta
    )

    print(
        "Maximum tensor delta:",
        max_delta
    )


    print()
    print("Top changed modules:")

    for k, v in sorted(
        module_delta.items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]:

        print(
            k,
            v
        )


    result = {

        "source_checkpoint": str(SOURCE),

        "adapted_checkpoint": str(ADAPTED),

        "source_sha256": sha256(SOURCE),

        "adapted_sha256": sha256(ADAPTED),

        "changed_tensors": len(changed),

        "total_absolute_delta": total_abs_delta,

        "maximum_tensor_delta": max_delta,

        "top_module_delta": dict(
            sorted(
                module_delta.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        ),

        "analysis_only": True,

        "training_performed": False

    }


    RESULT_JSON.write_text(
        json.dumps(
            result,
            indent=2
        ),
        encoding="utf-8"
    )


    print()
    print("EXP-028 COMPLETE")

    print(
        "Saved:",
        RESULT_JSON
    )



if __name__ == "__main__":

    main()