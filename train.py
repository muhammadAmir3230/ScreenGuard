"""
Train the ScreenGuard detector (YOLO) on your laptop GPU.

Stage 1, synthetic only:
    python train.py --data datasets/synth/data.yaml --epochs 60

Stage 2, fine-tune on synthetic + your real labelled screenshots:
    python train.py --data datasets/mixed.yaml --epochs 40 --weights runs/screenguard/synth/weights/best.pt --name finetune
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="yolo11n.pt", help="yolo11n.pt (fast) or yolo11s.pt (more accurate)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=960, help="screens have small text; 960 beats 640")
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto-fit your GPU memory")
    ap.add_argument("--name", default="synth")
    ap.add_argument("--device", default=0)
    a = ap.parse_args()

    model = YOLO(a.weights)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        project=str(Path("runs/screenguard").resolve()),
        name=a.name,
        exist_ok=True,
        patience=15,
        # Screen-specific augmentation: no flips (text would be mirrored),
        # little colour jitter, mild scale for different display scaling.
        fliplr=0.0, flipud=0.0,
        hsv_h=0.02, hsv_s=0.4, hsv_v=0.3,
        degrees=0.0, shear=0.0, perspective=0.0,
        scale=0.35, translate=0.1,
        mosaic=0.5, mixup=0.0,
        close_mosaic=10,
        workers=4,
        plots=True,
    )
    metrics = model.val()
    print("mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)
    path = model.export(format="onnx", imgsz=a.imgsz, simplify=True)
    print("ONNX exported to", path)


if __name__ == "__main__":
    main()
