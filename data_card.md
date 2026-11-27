Data Card — FER2013

Status: Draft. Sample counts verified 2026-11-17 from the local image-folder download. Validation split carved out of train on 2026-11-25 (seed 42, stratified by class). Kaggle version/download date, corrupted-image check, and preprocessing are still to be completed.

Dataset Source

* Dataset: FER2013 (Facial Expression Recognition 2013).
* Source: Kaggle, Facial Expression Recognition Challenge.
* Exact dataset version and download URL: To be recorded after download.
* Download date: To be recorded.
* Redistribution: Raw dataset images will not be included in this public repository.

Data Format

* Input: 48 × 48 grayscale facial image.
* Target: One of seven facial-expression categories.
* Classes: angry, disgust, fear, happy, sad, surprise, neutral.

Dataset Splits

This download is image folders, not fer2013.csv: data/train/<expression>/*.jpg and data/test/<expression>/*.jpg. There was no pre-made validation split. Validation was carved out of train on 2026-11-25 by src/split_validation.py (seed 42, stratified by class; files were moved, not copied).

* Train: 25,120
* Validation: 3,589
* Test: 7,178

Train before the split was 28,709. Actual sample counts were verified 2026-11-17 by src/load_data.py, which counted files per expression folder, and the split was re-counted from disk by src/split_validation.py.

Class Imbalance

Exact counts after the validation split:

| Expression | Train | Validation | Test |
|---|---:|---:|---:|
| angry | 3,496 | 499 | 958 |
| disgust | 381 | 55 | 111 |
| fear | 3,585 | 512 | 1,024 |
| happy | 6,313 | 902 | 1,774 |
| neutral | 4,344 | 621 | 1,233 |
| sad | 4,226 | 604 | 1,247 |
| surprise | 2,775 | 396 | 831 |
| Total | 25,120 | 3,589 | 7,178 |

Disgust is only 381 out of 25,120 in train after the split, about 1.5% of train. Happy is 6,313, about 16.6x disgust.

Planned handling: Evaluate per-class performance and experiment with class weighting.

Label Quality

FER2013 contains ambiguous and potentially mislabeled examples.

Some classification errors may reflect ambiguity in the dataset labels rather than model failure alone.

A specific label-noise percentage will not be reported without a reliable supporting source.

Preprocessing

To be documented after implementation:

* Image rescaling and normalization.
* Input formatting.
* Data augmentation, if used.
* Any excluded or corrupted samples.

Limitations and Responsible Use

* Facial-expression categories do not necessarily represent a person’s actual emotional state.
* Dataset imbalance and ambiguous labels can affect model performance.
* Results may not generalize to real-world images or different populations.
* This project is not intended for diagnosing mental-health conditions, predicting internal emotions, or clinical decision-making.

Licensing and Redistribution

The exact Kaggle dataset terms will be reviewed before publishing any dataset-derived material.

This repository will contain original project code and documentation, but raw FER2013 images will not be redistributed without verified permission.

To Complete After First Data Load

* [ ]	Record the exact Kaggle dataset URL and version.
* [ ]	Record the download date and verify dataset terms.
* [x]	Calculate actual sample counts for each split.
* [x]	Calculate per-class distributions.
* [ ]	Check for corrupted or unreadable images.
* [ ]	Document preprocessing and normalization.
* [ ]	Document augmentation settings, if used.