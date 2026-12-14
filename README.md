# 🔒 ScreenGuard: AI Privacy Shield for Presentations

Plug your laptop into a projector and open WhatsApp, and the whole room sees your contacts, group names and messages.
**ScreenGuard** is a custom-trained object detector that finds private content on screen **in any app** (WhatsApp Desktop/Web, Telegram, Instagram DMs, Gmail, Teams, notification pop-ups) and pixelates it live whenever an external display is connected.

Detected classes: `contact_name` · `message_preview` · `profile_photo` · `message_bubble` · `notification` · `browser_tab` · `bookmark`

**Your laptop screen stays normal. Only the audience sees the blur.**

```
                         ┌──────────────► PROJECTOR (Windows "Extend")
 laptop screen ──capture─┤  YOLO11 boxes   fullscreen blurred mirror
 (30 fps)                │  + pixelate     ├──► GOOGLE MEET / ZOOM / TEAMS
                         └──────────────►  "ScreenGuard Presenter" window → share it
```

## Pipeline
| Stage | Script | What it does |
|---|---|---|
| 1. Synthetic data | `data_gen/generate.py` | Renders thousands of random chat apps, inboxes, phone chats and pop-ups (light/dark, Malay/English, different scales) with **automatic, exact labels from the DOM** |
| 2. Check labels | `tools/visualize_labels.py` | Draws the boxes so you can check them |
| 3. Train | `train.py` | YOLO11 on your GPU, with augmentation tuned for screens (no flips), exports ONNX |
| 4. Real data | `tools/collect_screens.py` | Press F9 to capture your real screens |
| 5. Pre-label | `tools/prelabel.py` | The model draws boxes and you only correct them in Label Studio |
| 6. Fine-tune | `tools/make_mixed.py` + `train.py` | Synthetic + real, validated on **real screens only** |
| 7. Run live | `app/screenguard.py` | Tray app: auto-on when HDMI is connected, hover to reveal, panic hotkey |

## Setup (Windows, NVIDIA GPU)
```bash
python -m venv .venv && .venv\Scripts\activate
# PyTorch with CUDA: copy the exact command for your CUDA version from https://pytorch.org/get-started/locally
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
playwright install chromium
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

## Try it right now (before training)
`weights/starter_synthetic.pt` is a small demo model (CPU-trained in the cloud on 450 synthetic images, a few epochs). It's good enough to test the app:
```bash
python app/screenguard.py --weights weights/starter_synthetic.pt --verbose
```
It will miss things and blur some wrong areas. Train your own with the steps below.
`docs/demo_your_screen.jpg` shows it running on your Opera screenshot: your laptop on top, the audience view below.

## Step by step
```bash
# 1) Synthetic dataset (about 4000 images, 10-20 min)
python data_gen/generate.py --n 4000 --out datasets/synth
python tools/visualize_labels.py datasets/synth/images/train --n 12 --out check

# 2) Train on synthetic data
python train.py --data datasets/synth/data.yaml --epochs 60 --name synth
#    If you run out of GPU memory, add --batch 8 or --imgsz 768

# 3) Collect 200-400 REAL screenshots (vary apps, light/dark mode, chats, notifications,
#    plus slides and browsers with nothing private as negatives)
python tools/collect_screens.py --out datasets/real/raw

# 4) Pre-label, then correct in Label Studio (use a separate venv: pip install label-studio)
python tools/prelabel.py --weights runs/screenguard/synth/weights/best.pt --images datasets/real/raw
#    Label Studio: set env LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true and
#    LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<drive root, e.g. C:\\>, add Local Storage pointing at datasets/real/raw,
#    use "Object Detection with Bounding Boxes" with the 5 class names, import
#    labelstudio_tasks.json, fix the boxes, then Export → YOLO and unzip into datasets/real/labelstudio_export

# 5) Fine-tune on synthetic + real
python tools/make_mixed.py --real datasets/real/labelstudio_export --synth datasets/synth
python train.py --data datasets/mixed.yaml --epochs 40 --weights runs/screenguard/synth/weights/best.pt --name finetune

# 6) Run it
python app/screenguard.py --weights runs/screenguard/finetune/weights/best.pt --verbose
```

## Using the live app

### Presenting on a projector / HDMI
1. Start ScreenGuard. A tray icon appears.
2. Plug in HDMI and press **Win+P → Extend**. (Not Duplicate: Windows can't show different images on two screens in Duplicate mode.)
3. The projector now shows a **live blurred copy of your laptop screen**, and your laptop looks completely normal.
4. PowerPoint: *Slide Show → Set Up Slide Show → Monitor: Primary*, and turn off Presenter View. The slideshow then plays on your laptop and appears on the projector through ScreenGuard.

If you leave Windows on **Duplicate**, ScreenGuard falls back to an overlay that blurs both screens, and shows a tip to switch to Extend.

### Presenting on Google Meet / Zoom / Teams
1. Press **Ctrl+Alt+M** (or tray → *Presenter window*).
2. In Meet: **Present now → A window → "ScreenGuard Presenter"**. Do **not** choose "Entire screen", because that would show the raw screen.
3. Meet viewers get the blurred copy of your screen, with the mouse pointer drawn in.
   - With a second screen connected, the presenter window sits there.
   - With only your laptop, it's parked just off the right edge of your screen, so you never see it but Meet can still capture it.

### Hotkeys
| Key | Action |
|---|---|
| `Ctrl+Alt+P` | Blur on/off |
| `Ctrl+Alt+M` | Presenter window for Meet on/off |
| `Ctrl+Alt+H` | Panic: the audience sees "Presentation paused" |
| Hold `Alt` + hover | Reveal just that one item to the audience |

## Known limits (worth mentioning in your write-up)
- **Latency:** the audience copy is about 30 fps. A newly opened chat can show for 1 detection cycle (about 80-150 ms on a GPU) before it's pixelated. `--hold` keeps patches steady while you scroll.
- **Extend mode moves your cursor across** to the projector side if you push it past the right edge. Just move it back.
- **Off-screen presenter window:** if Meet shows a black or frozen window for it, drag it onto a second screen. Windows' window capture usually renders off-screen windows, but some driver/Chrome versions don't.
- **Windows toast notifications** are covered too, because they're part of the captured screen. Turning on Do Not Disturb while presenting is still a good habit.
- Accuracy on real apps depends on steps 3-5. Synthetic data teaches the general idea; your real screenshots teach the real apps (your Opera tab strip, WhatsApp Desktop and so on).

## Portfolio metrics to report
- mAP50 / mAP50-95 per class on the **real** validation set (synthetic-only vs fine-tuned, which is a nice ablation)
- Inference ms/frame on your GPU (`--verbose`)
- A before/after screen recording with HDMI connected

Sanity check run in the cloud: 300 synthetic images, 3 epochs, CPU only → **mAP50 0.72** (see `docs/sample_prediction.jpg`). `docs/sample_browser_labels.jpg` shows the auto-labelled browser layouts.
