"""Optional: train a YOLOv8 pothole detector. Run on a PC with a GPU or on
Google Colab, not on the Raspberry Pi.

1. Get pothole pictures with boxes, for example the India part of RDD2022:
   https://github.com/sekilab/RoadDamageDetector
   Unpack it so that you have <folder>/images/*.jpg and <folder>/annotations/xmls/*.xml
2. python3 tools/train_pothole.py <folder>
3. Copy best.pt to the Raspberry Pi and set "pothole_model" in config.json.
"""
import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET

POTHOLE = {"D40", "pothole"}      # D40 is the RDD2022 code for a pothole


def to_yolo(xml_path):
    """Pothole boxes from one Pascal VOC file, as YOLO text lines."""
    root = ET.parse(xml_path).getroot()
    w, h = (float(root.find("size/" + k).text) for k in ("width", "height"))
    lines = []
    for obj in root.iter("object"):
        if obj.find("name").text.strip() not in POTHOLE:
            continue
        x1, y1, x2, y2 = (float(obj.find("bndbox/" + k).text)
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def prepare(src, out, seed=0):
    """Makes train/val/test folders (70/20/10). Pictures without a pothole are
    kept as background, up to the same number as pictures with one."""
    with_hole, without = [], []
    xml_dir = os.path.join(src, "annotations", "xmls")
    for name in sorted(os.listdir(xml_dir)):
        stem = os.path.splitext(name)[0]
        picture = os.path.join(src, "images", stem + ".jpg")
        if name.endswith(".xml") and os.path.exists(picture):
            lines = to_yolo(os.path.join(xml_dir, name))
            (with_hole if lines else without).append((stem, picture, lines))
    if not with_hole:
        raise SystemExit("No potholes found in " + xml_dir)
    rng = random.Random(seed)
    rng.shuffle(without)
    items = with_hole + without[: len(with_hole)]
    rng.shuffle(items)
    a, b = int(len(items) * 0.7), int(len(items) * 0.9)
    for split, part in (("train", items[:a]), ("val", items[a:b]), ("test", items[b:])):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(out, kind, split), exist_ok=True)
        for stem, picture, lines in part:
            shutil.copy(picture, os.path.join(out, "images", split, stem + ".jpg"))
            with open(os.path.join(out, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
        print(f"{split}: {len(part)} pictures")
    path = os.path.join(out, "data.yaml")
    with open(path, "w") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\n"
                "val: images/val\ntest: images/test\nnames:\n  0: pothole\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default="pothole_data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()
    data = prepare(args.folder, args.out)
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    model.train(data=data, epochs=args.epochs, imgsz=args.size)
    result = model.val(data=data, split="test")
    print(f"Test set: precision {result.box.mp:.3f}, recall {result.box.mr:.3f}, "
          f"mAP50 {result.box.map50:.3f}")


if __name__ == "__main__":
    main()
