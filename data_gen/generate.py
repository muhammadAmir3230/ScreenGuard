"""
ScreenGuard synthetic dataset generator.

Renders random chat apps, inboxes, phone-style chats and notification pop-ups
(plus slides and desktops as negatives) and writes YOLO labels taken straight
from the DOM.

    python data_gen/generate.py --n 4000 --out datasets/synth
"""
import argparse, json, random
from pathlib import Path
from playwright.sync_api import sync_playwright

CLASSES = ["contact_name", "message_preview", "profile_photo", "message_bubble", "notification", "browser_tab", "bookmark"]
SIZES = [(1366, 768), (1920, 1080), (1536, 864), (1280, 800), (1440, 900), (1600, 900), (1280, 720), (2560, 1440)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="datasets/synth")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    tpl = (Path(__file__).parent / "template.html").resolve().as_uri()
    rng = random.Random(a.seed)
    stats = [0] * len(CLASSES)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = None
        for i in range(a.n):
            if i % 50 == 0:  # new screen size + display scaling every 50 images
                if page:
                    page.close()
                w, h = rng.choice(SIZES)
                scale = rng.choice([1, 1, 1.25, 1.5])
                page = browser.new_page(viewport={"width": int(w / scale), "height": int(h / scale)},
                                        device_scale_factor=scale)
                page.goto(tpl)
            res = page.evaluate("s => render(s)", a.seed * 1_000_000 + i)
            page.wait_for_timeout(20)
            split = "val" if rng.random() < a.val else "train"
            name = f"synth_{i:06d}"
            page.screenshot(path=str(out / "images" / split / f"{name}.jpg"), type="jpeg",
                            quality=rng.randint(70, 95))
            W, H = res["w"], res["h"]
            lines = []
            for b in res["boxes"]:
                cx, cy = (b["x1"] + b["x2"]) / 2 / W, (b["y1"] + b["y2"]) / 2 / H
                bw, bh = (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H
                lines.append(f'{b["c"]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
                stats[b["c"]] += 1
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{a.n} images")
        browser.close()

    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"names: {json.dumps(dict(enumerate(CLASSES)))}\n")
    print("done. boxes per class:", dict(zip(CLASSES, stats)))
    print("dataset config:", yaml)


if __name__ == "__main__":
    main()
