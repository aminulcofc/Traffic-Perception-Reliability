import json
from pathlib import Path

RAW = Path(r"F:\traffic-ctta-data\BDD100K\raw")
OUT = Path(r"C:\Users\aminu\traffic-ctta-thesis\data\manifests")
OUT.mkdir(parents=True, exist_ok=True)

IMG_ROOT = Path(r"F:\traffic-ctta-data\BDD100K\yolo\images")
LABEL_ROOT = RAW / "bdd100k_det_20_labels_trainval" / "bdd100k" / "labels" / "det_20"

DOMAINS = {
    "D0_ClearDay": lambda a: a.get("weather") == "clear"
        and a.get("timeofday") == "daytime"
        and a.get("scene") in {"city street", "highway"},

    "D1_OvercastDay": lambda a: a.get("weather") == "overcast"
        and a.get("timeofday") == "daytime"
        and a.get("scene") in {"city street", "highway"},

    "D2_RainyDay": lambda a: a.get("weather") == "rainy"
        and a.get("timeofday") == "daytime"
        and a.get("scene") in {"city street", "highway"},

    "D3_ClearDawnDusk": lambda a: a.get("weather") == "clear"
        and a.get("timeofday") == "dawn/dusk"
        and a.get("scene") in {"city street", "highway"},

    "D4_ClearNight": lambda a: a.get("weather") == "clear"
        and a.get("timeofday") == "night"
        and a.get("scene") in {"city street", "highway"},
}

for split in ["train", "val"]:
    label_file = LABEL_ROOT / f"det_{split}.json"
    with open(label_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for domain_name, rule in DOMAINS.items():
        paths = [
            str(IMG_ROOT / split / x["name"])
            for x in data
            if rule(x.get("attributes", {}))
        ]

        paths = sorted(paths)

        out_file = OUT / f"{domain_name}_{split}.txt"
        out_file.write_text("\n".join(paths) + "\n", encoding="utf-8")

        print(f"{out_file.name}: {len(paths)}")
