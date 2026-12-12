from pathlib import Path
import csv

OUT = Path(r"C:\Users\aminu\traffic-ctta-thesis\experiments\EXP-010_BaseDetector_DomainGap_Decision")
OUT.mkdir(parents=True, exist_ok=True)

# Frozen official source references
SOURCE_11 = 0.381
SOURCE_V8 = 0.379

# Frozen target-domain mAP50-95
yolo11 = {
    "D1_OvercastDay": 0.359,
    "D2_RainyDay": 0.378,
    "D3_ClearDawnDusk": 0.378,
    "D4_ClearNight": 0.258,
}

yolov8 = {
    "D1_OvercastDay": 0.360,
    "D2_RainyDay": 0.380,
    "D3_ClearDawnDusk": 0.397,
    "D4_ClearNight": 0.262,
}

rows = []

for domain in yolo11:
    gap11 = SOURCE_11 - yolo11[domain]
    gap8 = SOURCE_V8 - yolov8[domain]

    rows.append({
        "domain": domain,
        "yolo11_map5095": yolo11[domain],
        "yolo11_gap": gap11,
        "yolov8_map5095": yolov8[domain],
        "yolov8_gap": gap8,
        "both_ge_5pt": gap11 >= 0.05 and gap8 >= 0.05,
        "both_ge_10pt": gap11 >= 0.10 and gap8 >= 0.10,
    })

num_both_5 = sum(r["both_ge_5pt"] for r in rows)
num_both_10 = sum(r["both_ge_10pt"] for r in rows)

preferred_domains = 2

if num_both_5 >= preferred_domains:
    decision = "PREFERRED_MULTI_DOMAIN_SHIFT_PATTERN_MET"
elif num_both_10 >= 1:
    decision = "STRONG_REPRODUCIBLE_SINGLE_DOMAIN_SHIFT"
else:
    decision = "INSUFFICIENT_DOMAIN_SHIFT_REDESIGN_REQUIRED"

csv_path = OUT / "EXP-010_domain_gap_decision.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "domain",
        "yolo11_map5095",
        "yolo11_gap",
        "yolov8_map5095",
        "yolov8_gap",
        "both_ge_5pt",
        "both_ge_10pt",
    ])

    for r in rows:
        writer.writerow([
            r["domain"],
            f"{r['yolo11_map5095']:.3f}",
            f"{r['yolo11_gap']:.3f}",
            f"{r['yolov8_map5095']:.3f}",
            f"{r['yolov8_gap']:.3f}",
            r["both_ge_5pt"],
            r["both_ge_10pt"],
        ])

print("EXP-010 Base Detector Domain-Gap Decision")
print("========================================")
print()

for r in rows:
    print(
        f"{r['domain']}: "
        f"YOLO11 gap={r['yolo11_gap']*100:.1f} pts, "
        f"YOLOv8 gap={r['yolov8_gap']*100:.1f} pts, "
        f"both>=5pt={r['both_ge_5pt']}, "
        f"both>=10pt={r['both_ge_10pt']}"
    )

print()
print(f"Domains where BOTH detectors show >=5-point degradation: {num_both_5}/4")
print(f"Domains where BOTH detectors show >=10-point degradation: {num_both_10}/4")
print(f"Decision: {decision}")

if decision == "STRONG_REPRODUCIBLE_SINGLE_DOMAIN_SHIFT":
    print()
    print("Protocol interpretation:")
    print("The preferred multi-domain shift pattern is not met.")
    print("However, D4 Night shows a strong >10-point degradation reproduced by both detectors.")
    print("Do not discard the benchmark.")
    print("Proceed with Night as the primary adaptation domain.")
    print("Treat D1-D3 as weak-shift controls/supplementary domains.")
    print("Do not claim broad multi-domain robustness failure from D1-D4.")
