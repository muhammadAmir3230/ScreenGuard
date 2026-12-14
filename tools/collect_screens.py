"""
Collect REAL screenshots from your own laptop for fine-tuning.

Run it, then open WhatsApp Desktop / Web, Telegram, IG DMs, Gmail, Teams and so on.
Press F9 to save a screenshot of every monitor. Ctrl+C to stop.
Aim for 200-400 varied shots: light/dark mode, different chats, windows
half-open, notifications popping up, and normal slides/browsers (negatives).

    python tools/collect_screens.py --out datasets/real/raw
"""
import argparse, time
from pathlib import Path
import mss, mss.tools
import keyboard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/real/raw")
    ap.add_argument("--key", default="F9")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    count = [len(list(out.glob("*.png")))]

    def snap():
        with mss.mss() as sct:
            for i, mon in enumerate(sct.monitors[1:], 1):
                img = sct.grab(mon)
                p = out / f"real_{int(time.time() * 1000)}_m{i}.png"
                mss.tools.to_png(img.rgb, img.size, output=str(p))
                count[0] += 1
        print(f"saved ({count[0]} total)")

    keyboard.add_hotkey(a.key, snap)
    print(f"Press {a.key} to capture. Ctrl+C to quit. Saving to {out}")
    try:
        keyboard.wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
