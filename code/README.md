# African Wildlife Detection Using YOLO11

AIDE 3628 Image Processing, 2026 Fall, term project.
Muhammet Berke Ağaya, 5001230021, İstanbul University.

A YOLO11s detector fine-tuned to find **buffalo, elephant, rhino and zebra** in images.

| Test set (226 images, 384 animals) | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| all classes | 0.950 | 0.925 | 0.937 | 0.975 | 0.816 |

Deduplicated test set (207 images, 354 animals; 19 test photos that repeat a train/val photo removed, see *Duplicate check*): P 0.946 · R 0.917 · F1 0.931 · mAP@0.5 0.973 · mAP@0.5:0.95 0.808 (`results/test_metrics_dedup.csv`).

## Files

| Path | What it is |
|---|---|
| `AnimalDetection_kaggle_executed.ipynb` | The full pipeline, run on Kaggle (T4 GPU) with all outputs: dataset audit, split, training, test evaluation, error analysis |
| `demo.py` | Live demo: detects animals in an input image or folder and shows/saves the result |
| `evaluate_test.py` | Rebuilds the test split from `results/split.json` and re-evaluates the model locally |
| `check_duplicates.py` | Finds repeated photos across the train/val/test split (perceptual hash) and writes a deduplicated split |
| `weights/best.pt` | Trained model (best validation epoch, 88) |
| `results/` | Test metrics (CSV), per-image and per-object results, split file, figures |
| `requirements.txt` | Python packages |

The dataset is **not** included (as required). Download it from
https://www.kaggle.com/datasets/biancaferreira/african-wildlife and unzip it so that
`archive/buffalo`, `archive/elephant`, `archive/rhino` and `archive/zebra` exist.

## Run the demo

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python demo.py path\to\image.jpg      # any image file or a folder of images
```

A window shows the boxes (press any key for the next image, `q` to quit) and the console prints
the count per species. Annotated images are saved to `demo_output/`. Options: `--conf 0.3`,
`--weights path/to/best.pt`, `--no-show`.

## Re-check the test metrics

```
python evaluate_test.py          # needs archive/ (the dataset) and results/split.json
```

This takes about 5 seconds on a laptop GPU and prints the same class-based table as the report.

## Duplicate check

The dataset contains some photos more than once. `check_duplicates.py` compares a 64-bit difference hash
(dHash) of every image and flags val/test images within 4 bits of a train (or, for test, val) image.
It finds 19 of the 226 test images (13 exact hash matches with train), lists them in
`results/duplicates.csv` and writes `results/split_dedup.json` without them. To evaluate on the clean 207:

```
python check_duplicates.py
python evaluate_test.py --split results/split_dedup.json --csv results/test_metrics_dedup.csv
```

The scores drop only slightly (mAP@0.5 0.975 → 0.973, mAP@0.5:0.95 0.816 → 0.808), so the duplicates
do not explain the result.

## Re-train (Kaggle)

Open the notebook on Kaggle, *Add Input* → "african-wildlife" (Bianca Ferreira), set
Accelerator to GPU T4 and Internet to On, then *Run All* (about 30 minutes).
