from pathlib import Path
import csv

OUT = Path(r"C:\Users\aminu\traffic-ctta-thesis\experiments\EXP-007_YOLO11s_MultiDomain_Frozen_Analysis")
OUT.mkdir(parents=True, exist_ok=True)

SOURCE_MAP = 0.381

domains = [
    {
        "domain": "D0",
        "condition": "Clear-Day",
        "precision": 0.687,
        "recall": 0.511,
        "map50": 0.572,
        "map5095": 0.381,
    },
    {
        "domain": "D1",
        "condition": "Overcast-Day",
        "precision": 0.670,
        "recall": 0.483,
        "map50": 0.556,
        "map5095": 0.359,
    },
    {
        "domain": "D2",
        "condition": "Rainy-Day",
        "precision": 0.716,
        "recall": 0.463,
        "map50": 0.551,
        "map5095": 0.378,
    },
    {
        "domain": "D3",
        "condition": "Clear-DawnDusk",
        "precision": 0.734,
        "recall": 0.425,
        "map50": 0.530,
        "map5095": 0.378,
    },
    {
        "domain": "D4",
        "condition": "Clear-Night",
        "precision": 0.570,
        "recall": 0.381,
        "map50": 0.404,
        "map5095": 0.258,
    },
]

for row in domains:
    gap = SOURCE_MAP - row["map5095"]

    row["domain_gap"] = gap
    row["gap_percentage_points"] = gap * 100

    row["relative_degradation_percent"] = (
        (gap / SOURCE_MAP) * 100 if row["domain"] != "D0" else 0.0
    )

    row["threshold_5pt"] = (
        "SOURCE"
        if row["domain"] == "D0"
        else ("MET" if gap >= 0.05 else "NOT_MET")
    )

    row["threshold_10pt"] = (
        "SOURCE"
        if row["domain"] == "D0"
        else ("MET" if gap >= 0.10 else "NOT_MET")
    )

csv_path = OUT / "EXP-007_multidomain_summary.csv"

fields = [
    "domain",
    "condition",
    "precision",
    "recall",
    "map50",
    "map5095",
    "domain_gap",
    "gap_percentage_points",
    "relative_degradation_percent",
    "threshold_5pt",
    "threshold_10pt",
]

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    formatted_rows = []
    for x in domains:
        formatted_rows.append({
            "domain": x["domain"],
            "condition": x["condition"],
            "precision": f"{x['precision']:.3f}",
            "recall": f"{x['recall']:.3f}",
            "map50": f"{x['map50']:.3f}",
            "map5095": f"{x['map5095']:.3f}",
            "domain_gap": f"{x['domain_gap']:.3f}",
            "gap_percentage_points": f"{x['gap_percentage_points']:.1f}",
            "relative_degradation_percent": f"{x['relative_degradation_percent']:.1f}",
            "threshold_5pt": x["threshold_5pt"],
            "threshold_10pt": x["threshold_10pt"],
        })

    writer.writerows(formatted_rows)

targets = domains[1:]

mean_target_map = sum(x["map5095"] for x in targets) / len(targets)
mean_target_gap = sum(x["domain_gap"] for x in targets) / len(targets)

num_primary = sum(x["domain_gap"] >= 0.05 for x in targets)
num_strong = sum(x["domain_gap"] >= 0.10 for x in targets)

print("EXP-007 MULTI-DOMAIN FROZEN ANALYSIS")
print("====================================")
print()

for x in domains:
    print(
        f"{x['domain']} {x['condition']}: "
        f"mAP50-95={x['map5095']:.3f}, "
        f"gap={x['domain_gap']:.3f}, "
        f"gap_pts={x['gap_percentage_points']:.1f}, "
        f"relative_drop={x['relative_degradation_percent']:.1f}%, "
        f"5pt={x['threshold_5pt']}, "
        f"10pt={x['threshold_10pt']}"
    )

print()
print(f"Mean target mAP50-95: {mean_target_map:.3f}")
print(f"Mean target domain gap: {mean_target_gap:.3f}")
print(f"Domains meeting >=5-point threshold: {num_primary}/4")
print(f"Domains meeting >=10-point threshold: {num_strong}/4")
print(f"CSV saved to: {csv_path}")

preferred_primary_domains = 2
preferred_strong_domains = 1

primary_pattern_met = num_primary >= preferred_primary_domains
strong_pattern_met = num_strong >= preferred_strong_domains

if primary_pattern_met and strong_pattern_met:
    protocol_status = "PREFERRED_DOMAIN_GAP_PATTERN_MET"
elif num_primary >= 1 and strong_pattern_met:
    protocol_status = "PARTIAL_PATTERN_MET_STRONG_SINGLE_DOMAIN"
else:
    protocol_status = "PREFERRED_DOMAIN_GAP_PATTERN_NOT_MET"

print()
print("Frozen protocol assessment:")
print(f"Preferred >=5-point domains: {preferred_primary_domains}")
print(f"Observed >=5-point domains: {num_primary}")
print(f"Preferred >=10-point domains: {preferred_strong_domains}")
print(f"Observed >=10-point domains: {num_strong}")
print(f"Protocol status: {protocol_status}")
