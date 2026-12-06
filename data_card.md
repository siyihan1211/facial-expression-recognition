# Data Card — FER2013

## Dataset source and status

FER2013 (Facial Expression Recognition 2013) is used in its image-folder format from Kaggle:

- Dataset page: https://www.kaggle.com/datasets/msambare/fer2013 (FER-2013; page last updated 2020-07-19)
- Download date: 2026-10-12

This Kaggle page is a community-uploaded mirror of the original challenge data, not the original challenge release itself. The license and redistribution terms shown on the page have not yet been recorded here. Raw images are not included in this repository.

The task is seven-class classification of static 48 × 48 grayscale facial images. The labels are angry, disgust, fear, happy, neutral, sad and surprise. These labels are annotations of expressions, not verified internal emotional states.

## Split construction and class distribution

The downloaded folders contained 28,709 training and 7,178 test images. On November 25, 2026, a stratified 3,589-image validation split was moved from the training folder using `src/split_validation.py` (seed 42). The combined test folder contains 7,178 images, corresponding in size to the original public and private test sets together; individual original partition membership has not been independently verified here.

| Expression | Train | Validation | Test |
|---|---:|---:|---:|
| Angry | 3,496 | 499 | 958 |
| Disgust | 381 | 55 | 111 |
| Fear | 3,585 | 512 | 1,024 |
| Happy | 6,313 | 902 | 1,774 |
| Neutral | 4,344 | 621 | 1,233 |
| Sad | 4,226 | 604 | 1,247 |
| Surprise | 2,775 | 396 | 831 |
| **Total** | **25,120** | **3,589** | **7,178** |

The split remains fixed across V1 and V2 and all training seeds. Disgust accounts for approximately 1.5% of training images, while happy has roughly 16.6 times as many samples. Accuracy alone can therefore obscure rare-class performance; macro-F1, per-class recall and confusion matrices are also reported.

## Data integrity and duplicate audit

The December 3 image-readability check (`src/check_images.py`) reported zero unreadable images among all 35,887 files. The split manifest (`splits/manifest.csv`) records split, class, filename and SHA-1 hash of the standardized 48 × 48 grayscale pixels. `src/make_manifest.py` identifies repeated pixel hashes, including across splits and across different labels, and records them in `splits/duplicates.csv`. Identical standardized pixels are detected even if the original file encodings differ.

| Evaluation split | Full count | Excluded by exact cross-split match | Clean count |
|---|---:|---:|---:|
| Validation | 3,589 | 258 (7.19%) | 3,331 |
| Test | 7,178 | 568 (7.91%) | 6,610 |

Clean validation excludes images matching any training image. Clean test excludes images matching any training or validation image. Duplicate filtering is used for secondary evaluation; the training data and original splits were not modified by the audit. The clean subsets are not newly collected datasets, and within-split duplicates, near-duplicates, and shared identities are not ruled out.

The importance of this check is visible in the V2 results: ResNet18's mean validation accuracy decreases from 66.85% to 64.58% on clean validation, and mean test accuracy from 65.45% to 62.99% on clean test. Both full and clean results are retained for transparency.

## Preprocessing

All splits share the same preprocessing in `src/fer_common.py`: images are converted to grayscale, resized to 48 × 48, converted to floating point in [0, 1], then normalized with mean 0.5 and standard deviation 0.5.

For ResNet18, inputs are mapped back to [0, 1], repeated into three channels, resized to 96 × 96 and normalized with ImageNet statistics inside the model. Upsampling does not restore missing image detail.

In V1 augmentation runs only, training images undergo random horizontal flips (probability 0.5), rotation up to ±10 degrees, and translation up to ±4 pixels. Rotation and translation use bilinear interpolation and a grayscale fill value of 128. Validation and test images are never augmented. The reported V2 configurations did not use augmentation.

## Class imbalance handling

The V1 baseline used inverse-frequency weights, N/(7 × class count). The resulting weights in class order were approximately 1.03, 9.42, 1.00, 0.57, 0.83, 0.85 and 1.29. V1 also tested unweighted cross-entropy. V2 tested unweighted cross-entropy and square-root inverse-frequency weights, reducing the disgust weight to approximately 3.07.

In V2, square-root weighting improved mean validation macro-F1 relative to the scheduled unweighted SmallCNN (0.5052 vs. 0.4829), with lower mean accuracy (56.06% vs. 58.11%). This advantage was unstable across seeds (macro-F1 0.468–0.544; disgust recall 0.04–0.49), and one seed fell below the unweighted setting. The selected unweighted SmallCNN still had zero disgust recall across its three seeds, whereas the pretrained ResNet18 achieved 58.79% mean validation disgust recall. These findings are configuration-specific and do not establish that class weighting is generally ineffective.

## Evaluation history

The original test folder was first evaluated in V1 and reused in V2. The V2 protocol chose settings using validation results and evaluated all three seeds for each selected model setting. Results on the full and clean subsets are reported separately. Because test results were known from V1, V2 is not a fully untouched external test. The clean subsets also cannot remove the effect of earlier checkpoint selection on the original validation set.

## Label quality, representativeness and responsible use

FER2013 includes ambiguous labels and web-collected images. This project has not established a numerical label-error rate or demographic coverage. The duplicate audit found 1,516 groups of pixel-identical images, 752 of which span more than one split. In 57 groups, copies of the same image carry different labels; the most frequent conflicting pairs are fear/surprise (12 groups) and angry/sad (10 groups). Image readability does not establish annotation quality. Results may not transfer to real-world, dynamic, higher-resolution or demographically different images.

The dataset is used for educational research on expression classification and model errors. Neither facial appearance nor the dataset label is sufficient to infer a person's internal emotional state or mental-health status. The model is not intended for diagnosis, surveillance or consequential decisions about people.

## Remaining data documentation tasks

- Record the license and redistribution terms shown on the Kaggle dataset page.
- Verify the original public/private test membership if that distinction is used in external benchmark comparisons.
- Investigate near-duplicates, identity overlap and conflicting annotations; use a separately held-out dataset for any further confirmatory evaluation.

## Related files

[Split manifest](splits/manifest.csv) · [Duplicate audit](splits/duplicates.csv) · [Clean validation](results/val_clean_summary.csv) · [Test summary](results/test_summary.csv) · [README](README.md)
