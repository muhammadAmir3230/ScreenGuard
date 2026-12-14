"""
Combine the synthetic data with your labelled REAL screenshots (YOLO export
from Label Studio: a folder with images/ and labels/).

Validation uses REAL screenshots only, so the mAP you report shows how the
model does on real screens and not on its own synthetic data.

    python tools/make_mixed.py --real datasets/real/labelstudio_export --synth datasets/synth
"""
import argparse, json, random, shutil
from pathlib import Path

CLASSES = ["contact_name", "message_preview", "profile_photo", "message_bubble", "notification", "browser_tab", "bookmark"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--synth", default="datasets/synth")
    ap.add_argument("--out", default="datasets/real/split")
    ap.add_argument("--val", type=float, default=0.25)
    ap.add_argument("--oversample", type=int, default=3, help="copy real train images N times")
    a = ap.parse_args()

    real, out = Path(a.real), Path(a.out)
    imgs = sorted(p for p in (real / "images").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    random.Random(0).shuffle(imgs)
    nval = max(1, int(len(imgs) * a.val))
    for split, items in (("val", imgs[:nval]), ("train", imgs[nval:])):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        reps = a.oversample if split == "train" else 1
        for p in items:
            lbl = real / "labels" / (p.stem + ".txt")
            for k in range(reps):
                stem = p.stem if k == 0 else f"{p.stem}_dup{k}"
                shutil.copy(p, out / "images" / split / (stem + p.suffix))
                if lbl.exists():
                    shutil.copy(lbl, out / "labels" / split / (stem + ".txt"))
    synth = Path(a.synth).resolve().as_posix()
    yaml = Path("datasets/mixed.yaml")
    yaml.write_text(
        "train:\n"
        f"  - {synth}/images/train\n"
        f"  - {out.resolve().as_posix()}/images/train\n"
        f"val: {out.resolve().as_posix()}/images/val\n"
        f"names: {json.dumps(dict(enumerate(CLASSES)))}\n")
    print(f"real: {len(imgs) - nval} train (x{a.oversample}), {nval} val → {yaml}")


if __name__ == "__main__":
    main()
