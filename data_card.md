Data Card — FER2013

Status: Updated 2026-12-03. Sample counts, splits, preprocessing, augmentation, and corrupted-image check verified from code and disk. Still open: exact Kaggle dataset URL/version/download date.

Dataset Source

- Dataset: FER2013 (Facial Expression Recognition 2013).
- Source: Kaggle, Facial Expression Recognition Challenge.
- Exact dataset version and download URL: [TO RECORD — copy the URL of the Kaggle dataset page the images were downloaded from. Do not guess it.]
- Download date: [TO RECORD — the date the download completed. Sample counts were verified from disk on 2026-11-17.]
- Redistribution: Raw dataset images will not be included in this public repository.

Data Format

- Input: 48 × 48 grayscale facial image.
- Target: One of seven facial-expression categories.
- Classes: angry, disgust, fear, happy, sad, surprise, neutral.

Dataset Splits

This download is image folders, not fer2013.csv: data/train/<expression>/*.jpg and data/test/<expression>/*.jpg. There was no pre-made validation split. Validation was carved out of train on 2026-11-25 by src/split\_validation.py (seed 42, stratified by class; files were moved, not copied).

- Train: 25,120
- Validation: 3,589
- Test: 7,178

Train before the split was 28,709. Actual sample counts were verified 2026-11-17 by src/load\_data.py, which counted files per expression folder, and the split was re-counted from disk by src/split\_validation.py.

The test folder in this download holds 7,178 images: the 3,589-image public test set and the 3,589-image private test set combined (28,709 + 3,589 + 3,589 = 35,887 total).

Class Imbalance

Exact counts after the validation split:

| Expression | Train | Validation | Test |
| --- | --- | --- | --- |
| angry | 3,496 | 499 | 958 |
| disgust | 381 | 55 | 111 |
| fear | 3,585 | 512 | 1,024 |
| happy | 6,313 | 902 | 1,774 |
| neutral | 4,344 | 621 | 1,233 |
| sad | 4,226 | 604 | 1,247 |
| surprise | 2,775 | 396 | 831 |
| Total | 25,120 | 3,589 | 7,178 |

Disgust is only 381 out of 25,120 in train after the split, about 1.5% of train. Happy is 6,313, about 16.6x disgust.

Handling used: per-class performance reported for every run, and class weighting tested both ways. In this setup (lr 0.001, one seed) the weighted runs failed to train (training loss stayed near chance), while the unweighted runs reached 0.5177 / 0.4851 validation accuracy, so whether weighting helps is not settled here. Disgust remained unpredicted in all runs.

Label Quality

FER2013 contains ambiguous and potentially mislabeled examples.

Some classification errors may reflect ambiguity in the dataset labels rather than model failure alone.

A specific label-noise percentage will not be reported without a reliable supporting source.

Preprocessing

All splits: open with PIL, convert to grayscale ("L"), resize to 48x48, scale pixel values to [0, 1] (divide by 255), then normalize with (x - 0.5) / 0.5. Implemented in src/train\_baseline.py and reused identically by src/train\_experiment.py and src/evaluate\_test.py.

Data augmentation (training images only, --augment runs): random horizontal flip (p = 0.5), rotation up to +/-10 degrees (bilinear, fill 128), translation up to +/-4 px (affine, bilinear, fill 128). Validation and test images are never augmented.

Class weights (baseline and augmentation-only runs): inverse-frequency weights, total / (7 x class count): angry 1.03, disgust 9.42, fear 1.00, happy 0.57, neutral 0.83, sad 0.85, surprise 1.29. The two no-weights runs used unweighted loss.

Excluded samples: none excluded by the pipeline. Corrupted-image check: done 2026-12-03 with `python src/check_images.py` — all 35,887 images opened cleanly, 0 unreadable (train 25,120, val 3,589, test 7,178).

Limitations and Responsible Use

- Facial-expression categories do not necessarily represent a person’s actual emotional state.
- Dataset imbalance and ambiguous labels can affect model performance.
- Results may not generalize to real-world images or different populations.
- This project is not intended for diagnosing mental-health conditions, predicting internal emotions, or clinical decision-making.

Licensing and Redistribution

The exact Kaggle dataset terms will be reviewed before publishing any dataset-derived material.

This repository will contain original project code and documentation, but raw FER2013 images will not be redistributed without verified permission.

To Complete After First Data Load

- [ ] Record the exact Kaggle dataset URL and version. — OPEN, see Dataset Source above.
- [ ] Record the download date and verify dataset terms. — OPEN, see Dataset Source above.
- [x] Calculate actual sample counts for each split. — Done; see table above.
- [x] Calculate per-class distributions. — Done; see table above.
- [x] Check for corrupted or unreadable images. — Done 2026-12-03: 0 unreadable in all splits.
- [x] Document preprocessing and normalization. — Done; see Preprocessing above.
- [x] Document augmentation settings, if used. — Done; see Preprocessing above.ocument augmentation settings, if used.
