"""Draw YOLO labels on images to check they're right.
    python tools/visualize_labels.py datasets/synth/images/train --n 12 --out check
"""
import argparse, random
from pathlib import Path
from PIL import Image, ImageDraw

CLASSES = ["contact_name", "message_preview", "profile_photo", "message_bubble", "notification", "browser_tab", "bookmark"]
COLORS = ["#ff3b30", "#ff9500", "#34c759", "#0a84ff", "#bf5af2", "#ffd60a", "#64d2ff"]


def draw(img_path: Path, lbl_path: Path) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    W, H = im.size
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()[:5]
            c = int(c); cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=COLORS[c], width=2)
            d.text((cx - w / 2 + 2, cy - h / 2 - 11), CLASSES[c], fill=COLORS[c])
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="check")
    a = ap.parse_args()
    imgs = sorted(Path(a.images).glob("*.*"))
    Path(a.out).mkdir(exist_ok=True)
    for p in random.sample(imgs, min(a.n, len(imgs))):
        lbl = Path(str(p.parent).replace("images", "labels")) / (p.stem + ".txt")
        draw(p, lbl).save(Path(a.out) / (p.stem + "_check.jpg"))
    print("saved to", a.out)
