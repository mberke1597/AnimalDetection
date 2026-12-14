"""Live demo: detect buffalo / elephant / rhino / zebra in an input image with the trained YOLO11 model.

Usage (from the project folder):
    python demo.py path/to/image.jpg                # one image, opens a window with the detections
    python demo.py path/to/folder                   # every image in a folder, one after another
    python demo.py image.jpg --weights best.pt --conf 0.25 --no-show

Annotated images are always saved to demo_output/. Press any key in the window to go to the next image.
"""
import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

CLASSES = ['buffalo', 'elephant', 'rhino', 'zebra']
COLORS = {'buffalo': (0, 140, 255), 'elephant': (255, 144, 30), 'rhino': (240, 32, 160), 'zebra': (60, 20, 220)}  # BGR
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='image file or folder of images')
    ap.add_argument('--weights', default='weights/best.pt', help='trained model (default: weights/best.pt)')
    ap.add_argument('--conf', type=float, default=0.25, help='confidence threshold (default 0.25)')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--out', default='demo_output')
    ap.add_argument('--no-show', action='store_true', help='only save the images, do not open a window')
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        sys.exit(f'Weights not found: {weights}\nDownload best.pt from the Kaggle notebook output '
                 f'(runs/train/weights/best.pt) and put it at {weights}.')
    model = YOLO(str(weights))
    names = list(model.names.values())
    if names != CLASSES:
        print(f'WARNING: this model has {len(names)} classes ({names[:5]}...), not the 4 trained animal classes. '
              f'You are probably using the COCO-pretrained yolo11s.pt, not your trained best.pt.')

    src = Path(args.source)
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    if not images:
        sys.exit(f'No images found in {src}')
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    for img_path in images:
        res = model.predict(str(img_path), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        img = res.orig_img.copy()
        h, w = img.shape[:2]
        t = max(2, w // 400)
        counts = {}
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.int().tolist(), res.boxes.cls.int().tolist(),
                                          res.boxes.conf.tolist()):
            name = model.names[c]
            counts[name] = counts.get(name, 0) + 1
            color = COLORS.get(name, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
            label = f'{name} {s:.2f}'
            fs = t * 0.4
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
            ty = max(y1, th + 6)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
            cv2.putText(img, label, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)

        summary = ', '.join(f'{n} x{k}' for n, k in sorted(counts.items())) or 'no animals detected'
        speed = sum(res.speed.values())
        print(f'{img_path.name}: {summary}  ({speed:.0f} ms)')
        save_to = out / f'{img_path.stem}_det.jpg'
        cv2.imwrite(str(save_to), img)

        if not args.no_show:
            scale = min(1.0, 1200 / w, 800 / h)
            view = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
            cv2.imshow(f'YOLO11 African wildlife - {img_path.name} ({summary})', view)
            key = cv2.waitKey(0)
            cv2.destroyAllWindows()
            if key in (27, ord('q')):  # Esc / q stops the slideshow
                break
    print(f'Annotated images saved to {out.resolve()}')


if __name__ == '__main__':
    main()
