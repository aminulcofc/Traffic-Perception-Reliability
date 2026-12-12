import json
from pathlib import Path
from PIL import Image

RAW = Path(r"F:\traffic-ctta-data\BDD100K\raw")
OUT = Path(r"F:\traffic-ctta-data\BDD100K\yolo")
OUT.mkdir(parents=True, exist_ok=True)

IMG_ROOT = RAW / "bdd100k_images_100k" / "bdd100k" / "images" / "100k"
LABEL_ROOT = RAW / "bdd100k_det_20_labels_trainval" / "bdd100k" / "labels" / "det_20"

CLASS_MAP = {
    "car": 0,
    "truck": 1,
    "bus": 2,
    "motorcycle": 3,
}

for split in ["train", "val"]:
    json_path = LABEL_ROOT / f"det_{split}.json"
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    out_dir = OUT / "labels" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    converted_images = 0
    converted_boxes = 0
    empty_labels = 0

    for record in records:
        image_name = record["name"]
        image_path = IMG_ROOT / split / image_name

        with Image.open(image_path) as im:
            width, height = im.size

        lines = []

        for obj in record.get("labels", []):
            category = obj.get("category")
            box = obj.get("box2d")

            if category not in CLASS_MAP or not box:
                continue

            x1 = max(0.0, min(float(box["x1"]), width))
            y1 = max(0.0, min(float(box["y1"]), height))
            x2 = max(0.0, min(float(box["x2"]), width))
            y2 = max(0.0, min(float(box["y2"]), height))

            if x2 <= x1 or y2 <= y1:
                continue

            xc = ((x1 + x2) / 2.0) / width
            yc = ((y1 + y2) / 2.0) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height

            class_id = CLASS_MAP[category]
            lines.append(
                f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
            )
            converted_boxes += 1

        label_path = out_dir / f"{Path(image_name).stem}.txt"
        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8"
        )

        converted_images += 1
        if not lines:
            empty_labels += 1

    print(
        split.upper(),
        "images=", converted_images,
        "boxes=", converted_boxes,
        "empty_labels=", empty_labels
    )
