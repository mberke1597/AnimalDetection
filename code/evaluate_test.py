"""Re-evaluate the trained model on the held-out test split locally (GPU if available).

Rebuilds the exact test split from results/split.json (seed-42 split made in the Kaggle notebook)
using the original dataset folder (archive/), then runs Ultralytics validation on it.

Usage:  python evaluate_test.py [--weights weights/best.pt] [--data archive]
        python evaluate_test.py --split results/split_dedup.json --csv results/test_metrics_dedup.csv
        (split_dedup.json comes from check_duplicates.py; --csv writes the per-class table)
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

CLASSES = ['buffalo', 'elephant', 'rhino', 'zebra']


def build_test_split(src: Path, split_json: Path, dst: Path) -> Path:
    shutil.rmtree(dst, ignore_errors=True)
    (dst / 'images' / 'test').mkdir(parents=True)
    (dst / 'labels' / 'test').mkdir(parents=True)
    for item in json.loads(split_json.read_text())['test']:
        folder, name = item.split('/')
        img = src / folder / name
        stem = f'{folder}_{Path(name).stem}'
        shutil.copy(img, dst / 'images' / 'test' / f'{stem}{img.suffix.lower()}')
        lines = [l.strip() for l in img.with_suffix('.txt').read_text().split('\n') if l.split()]
        (dst / 'labels' / 'test' / f'{stem}.txt').write_text(''.join(l + '\n' for l in lines))
    yaml = dst / 'data.yaml'
    yaml.write_text(f'path: {dst.resolve().as_posix()}\ntrain: images/test\nval: images/test\ntest: images/test\n'
                    f'names: {dict(enumerate(CLASSES))}\n')
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='weights/best.pt')
    ap.add_argument('--data', default='archive', help='folder with buffalo/ elephant/ rhino/ zebra/')
    ap.add_argument('--split', default='results/split.json')
    ap.add_argument('--work', default='work_test', help='temporary folder for the rebuilt test set')
    ap.add_argument('--csv', default=None, help='optional: write the class table here (same columns as '
                                                'results/test_metrics.csv)')
    args = ap.parse_args()

    yaml = build_test_split(Path(args.data), Path(args.split), Path(args.work))
    device = 0 if torch.cuda.is_available() else 'cpu'
    print('device:', torch.cuda.get_device_name(0) if device == 0 else 'cpu')
    m = YOLO(args.weights).val(data=str(yaml), split='test', imgsz=640, batch=16, conf=0.001, iou=0.7,
                               device=device, workers=0, plots=False, verbose=True,
                               project=str(Path(args.work).resolve() / 'runs'), name='test', exist_ok=True)
    b = m.box
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    print(f'\n{"class":<10}{"P":>7}{"R":>7}{"F1":>7}{"mAP50":>8}{"mAP50-95":>10}')
    for i, c in enumerate(b.ap_class_index):
        print(f'{CLASSES[c]:<10}{b.p[i]:7.3f}{b.r[i]:7.3f}{f1(b.p[i], b.r[i]):7.3f}{b.ap50[i]:8.3f}{b.ap[i]:10.3f}')
    print(f'{"all":<10}{b.mp:7.3f}{b.mr:7.3f}{f1(b.mp, b.mr):7.3f}{b.map50:8.3f}{b.map:10.3f}')

    if args.csv:  # images / instances per class counted from the rebuilt label files
        images, instances = [0] * len(CLASSES), [0] * len(CLASSES)
        n_img = 0
        for lbl in sorted((Path(args.work) / 'labels' / 'test').glob('*.txt')):
            cls = [int(l.split()[0]) for l in lbl.read_text().splitlines() if l.split()]
            n_img += 1
            for c in set(cls):
                images[c] += 1
            for c in cls:
                instances[c] += 1
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['cls', 'images', 'instances', 'precision', 'recall', 'F1', 'mAP50', 'mAP50_95'])
            for i, c in enumerate(b.ap_class_index):
                w.writerow([CLASSES[c], images[c], instances[c], b.p[i], b.r[i], f1(b.p[i], b.r[i]),
                            b.ap50[i], b.ap[i]])
            w.writerow(['all', n_img, sum(instances), b.mp, b.mr, f1(b.mp, b.mr), b.map50, b.map])
        print('wrote', args.csv)


if __name__ == '__main__':
    main()
