"""
Pre-label your real screenshots with the synthetic model, so in Label Studio
you only FIX boxes instead of drawing every one from scratch.

    python tools/prelabel.py --weights runs/screenguard/synth/weights/best.pt \
        --images datasets/real/raw --out datasets/real/labelstudio_tasks.json

Then in Label Studio: create a project → Labeling Interface "Object Detection
with Bounding Boxes" with the 5 labels below → Import the JSON (serve images
with Label Studio local storage, see the README) → correct → Export as "YOLO".
"""
import argparse, json
from pathlib import Path
from ultralytics import YOLO

CLASSES = ["contact_name", "message_preview", "profile_photo", "message_bubble", "notification", "browser_tab", "bookmark"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="datasets/real/labelstudio_tasks.json")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--url-prefix", default="/data/local-files/?d=",
                    help="Label Studio local-files prefix")
    a = ap.parse_args()

    model = YOLO(a.weights)
    tasks = []
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for p in imgs:
        r = model.predict(str(p), conf=a.conf, imgsz=960, verbose=False)[0]
        H, W = r.orig_shape
        results = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            results.append({
                "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": W, "original_height": H, "score": s,
                "value": {"x": x1 / W * 100, "y": y1 / H * 100,
                          "width": (x2 - x1) / W * 100, "height": (y2 - y1) / H * 100,
                          "rectanglelabels": [CLASSES[int(c)]]},
            })
        tasks.append({"data": {"image": a.url_prefix + p.resolve().as_posix()},
                      "predictions": [{"model_version": "screenguard-synth", "result": results}]})
        print(f"{p.name}: {len(results)} boxes")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(tasks, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
