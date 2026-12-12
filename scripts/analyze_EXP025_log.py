import csv
from statistics import mean

path = r"experiments\milestone_3A_ctta\development\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3\adaptation_log.csv"

rows = []

with open(path, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        rows.append({
            "reliability": float(row["reliability"]),
            "cls_loss": float(row["cls_loss"]),
            "feature_loss": float(row["feature_loss"]),
            "total_loss": float(row["total_loss"])
        })


print("Total samples:", len(rows))

print("\n=== Overall statistics ===")

for key in [
    "reliability",
    "cls_loss",
    "feature_loss",
    "total_loss"
]:
    values = [r[key] for r in rows]

    print(
        key,
        "mean:", mean(values),
        "min:", min(values),
        "max:", max(values)
    )


print("\n=== Last 100 samples ===")

last100 = rows[-100:]

for key in [
    "reliability",
    "cls_loss",
    "feature_loss",
    "total_loss"
]:
    values = [r[key] for r in last100]

    print(
        key,
        "mean:", mean(values)
    )


print("\n=== First 100 samples ===")

first100 = rows[:100]

for key in [
    "reliability",
    "cls_loss",
    "feature_loss",
    "total_loss"
]:
    values = [r[key] for r in first100]

    print(
        key,
        "mean:", mean(values)
    )