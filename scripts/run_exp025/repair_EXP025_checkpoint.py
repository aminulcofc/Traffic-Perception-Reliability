from pathlib import Path
import torch

from ultralytics import YOLO


INPUT = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3"
    r"\EXP-025_ReliabilityFeatureConsistency_NeckCV3_fp32.pt"
)


OUTPUT = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3"
    r"\EXP-025_ReliabilityFeatureConsistency_NeckCV3_clean_fp32.pt"
)


# ------------------------------------------------------------
# Dummy hook functions
# Needed because the original checkpoint contains references
# to these functions
# ------------------------------------------------------------

def student_hook(module, inp, out):
    pass


def student_cv3_hook_0(module, inp, out):
    pass


def student_cv3_hook_1(module, inp, out):
    pass


def student_cv3_hook_2(module, inp, out):
    pass


print("Loading EXP-025 checkpoint...")


model = YOLO(str(INPUT))


print("Loaded successfully")


# Remove all forward hooks
for module in model.model.modules():

    if hasattr(module, "_forward_hooks"):
        module._forward_hooks.clear()


print("Hooks removed")


model.save(str(OUTPUT))


print()
print("=== CLEAN CHECKPOINT CREATED ===")
print(OUTPUT)