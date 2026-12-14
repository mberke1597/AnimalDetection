"""Check the train/val/test split for repeated photos (exact and near duplicates).

The dataset contains some photos more than once (re-uploads, crops, re-encodes). If a test image also
appears in the training set, the test metrics are optimistic. This script finds such cases with a
perceptual difference hash (dHash):

  * convert to grayscale, resize to 9x8 pixels,
  * compare each pixel with its right neighbour -> 64 bits,
  * two images are "near duplicates" if their hashes differ in <= --max-dist bits (0 = exact hash match).

It checks val against train, and test against train and val, then writes:
  results/duplicates.csv     one row per flagged image: split, image, closest_match, match_split, hamming_distance
  results/split_dedup.json   same as split.json but with the flagged test images removed

Evaluate on the deduplicated test set with:
  python evaluate_test.py --split results/split_dedup.json --csv results/test_metrics_dedup.csv

Usage:  python check_duplicates.py [--data archive] [--split results/split.json] [--max-dist 4]
Needs only Pillow and numpy.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def dhash(path: Path) -> np.ndarray:
    """64-bit difference hash as a boolean array of length 64."""
    a = np.asarray(Image.open(path).convert('L').resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def closest(h: np.ndarray, refs: list[tuple[str, str, np.ndarray]]):
    """Return (image, split, distance) of the reference hash closest to h."""
    dists = (np.stack([r[2] for r in refs]) != h).sum(axis=1)
    i = int(dists.argmin())
    return refs[i][0], refs[i][1], int(dists[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='archive', help='folder with buffalo/ elephant/ rhino/ zebra/')
    ap.add_argument('--split', default='results/split.json')
    ap.add_argument('--max-dist', type=int, default=4, help='max Hamming distance counted as a duplicate')
    ap.add_argument('--csv', default='results/duplicates.csv')
    ap.add_argument('--out-split', default='results/split_dedup.json')
    args = ap.parse_args()

    data = Path(args.data)
    split = json.loads(Path(args.split).read_text())
    hashes = {s: {p: dhash(data / p) for p in split[s]} for s in ('train', 'val', 'test')}
    refs = {s: [(p, s, h) for p, h in hashes[s].items()] for s in ('train', 'val')}

    rows = []
    for s, against in (('val', refs['train']), ('test', refs['train'] + refs['val'])):
        exact = near = 0
        for p, h in hashes[s].items():
            match, match_split, d = closest(h, against)
            if d <= args.max_dist:
                rows.append({'split': s, 'image': p, 'closest_match': match,
                             'match_split': match_split, 'hamming_distance': d})
                near += 1
                exact += d == 0
        print(f'{s:<5} ({len(hashes[s])} images) vs {"train" if s == "val" else "train+val"}: '
              f'{exact} exact, {near} within {args.max_dist} bits')
    tr = [r for r in rows if r['split'] == 'test' and r['match_split'] == 'train']
    print(f'      of the test hits, closest match in train: {sum(r["hamming_distance"] == 0 for r in tr)} exact, '
          f'{len(tr)} within {args.max_dist} bits (rest closest to a val image)')

    with open(args.csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['split', 'image', 'closest_match', 'match_split', 'hamming_distance'])
        w.writeheader()
        w.writerows(rows)

    drop = {r['image'] for r in rows if r['split'] == 'test'}
    dedup = dict(split, test=[p for p in split['test'] if p not in drop])
    Path(args.out_split).write_text(json.dumps(dedup, indent=1))
    print(f'test duplicates removed ({len(drop)}): {", ".join(sorted(drop))}')
    print(f'wrote {args.csv} ({len(rows)} rows) and {args.out_split} ({len(dedup["test"])} test images)')


if __name__ == '__main__':
    main()
