# data_card.md updates — exact replacement blocks

## 1. Status line (top of file)

Replace:
> Status: Draft. Sample counts verified 2026-11-17 from the local image-folder download. Validation split carved out of train on 2026-11-25 (seed 42, stratified by class). Kaggle version/download date, corrupted-image check, and preprocessing are still to be completed.

With:
> Status: Updated 2026-12-01. Sample counts, splits, preprocessing, and augmentation verified from code and disk. Still open: exact Kaggle dataset URL/version/download date, and the corrupted-image check (see below).

## 2. Dataset Source — the two "To be recorded" lines

Replace:
> - Exact dataset version and download URL: To be recorded after download.
> - Download date: To be recorded.

With:
> - Exact dataset version and download URL: [TO RECORD — copy the URL of the Kaggle dataset page the images were downloaded from. Do not guess it.]
> - Download date: [TO RECORD — the date the download completed. Sample counts were verified from disk on 2026-11-17.]

## 3. Preprocessing section — replaces the whole "To be documented after implementation" block

Replace:
> To be documented after implementation:
>
> - Image rescaling and normalization.
> - Input formatting.
> - Data augmentation, if used.
> - Any excluded or corrupted samples.

With:
> All splits: open with PIL, convert to grayscale ("L"), resize to 48x48, scale pixel values to [0, 1] (divide by 255), then normalize with (x - 0.5) / 0.5. Implemented in src/train_baseline.py and reused identically by src/train_experiment.py and src/evaluate_test.py.
>
> Data augmentation (training images only, --augment runs): random horizontal flip (p = 0.5), rotation up to +/-10 degrees (bilinear, fill 128), translation up to +/-4 px (affine, bilinear, fill 128). Validation and test images are never augmented.
>
> Class weights (baseline and augmentation-only runs): inverse-frequency weights, total / (7 x class count): angry 1.03, disgust 9.42, fear 1.00, happy 0.57, neutral 0.83, sad 0.85, surprise 1.29. The two no-weights runs used unweighted loss.
>
> Excluded samples: none excluded by the pipeline. Corrupted-image check: [NOT YET RUN — run `python src/check_images.py` from the repo root and paste its output here.]

## 4. Class Imbalance — "Planned handling" line

Replace:
> Planned handling: Evaluate per-class performance and experiment with class weighting.

With:
> Handling used: per-class performance reported for every run, and class weighting tested both ways. Weighting hurt (0.3266 with weights vs 0.5177 without, no augmentation). Disgust remained unpredicted in all runs.

## 5. "To Complete After First Data Load" checklist — replaces the whole list

Replace the list with:

> - [ ] Record the exact Kaggle dataset URL and version. — OPEN, see Dataset Source above.
> - [ ] Record the download date and verify dataset terms. — OPEN, see Dataset Source above.
> - [x] Calculate actual sample counts for each split. — Done; see table above.
> - [x] Calculate per-class distributions. — Done; see table above.
> - [ ] Check for corrupted or unreadable images. — Run `python src/check_images.py` from the repo root.
> - [x] Document preprocessing and normalization. — Done; see Preprocessing above.
> - [x] Document augmentation settings, if used. — Done; see Preprocessing above.

## Notes for the editor

- The Licensing and Redistribution section is intentionally unchanged: Kaggle terms were not verified for this update.
- Do not add a label-noise percentage anywhere in this file without a reliable supporting source.
