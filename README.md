# Facial Expression Recognition

An independent computer vision project inspired by Stanford's CS231n project guidelines. I investigate how training choices and model design affect facial-expression classification on FER2013, with particular attention to class imbalance, data leakage, and the relationship between model errors and findings from human perception research.

## Key findings

- An ImageNet-pretrained ResNet18 reached 65.45 ± 0.30% test accuracy and 0.642 macro-F1 (three seeds), compared with 56.94 ± 0.66% and 0.474 for the best SmallCNN. The gap persisted on test images without exact cross-split duplicates (62.99% vs. 55.03%).
- For SmallCNN, training for 30 instead of 10 epochs and adding a plateau scheduler raised validation accuracy from 51.77% (seed 42) to 58.11 ± 0.29% (three seeds). Inverse-frequency class weights substantially reduced validation accuracy under the initial setup (31.96–32.66%). Square-root weights raised mean macro-F1 at some cost in accuracy, but their gains on the rare disgust class varied widely across seeds.
- A duplicate audit found 1,516 groups of pixel-identical images (752 spanning splits, 57 with conflicting labels). Excluding cross-split copies lowered accuracy by about 1.5–2.5 percentage points without changing the model ranking.
- On the validation set, ResNet18 reduced several of SmallCNN's most frequent errors (e.g., angry → sad from 25.52% to 12.83%) and raised disgust recall from 0% to 58.79%. Higher accuracy did not necessarily bring individual confusion rates closer to those reported for human observers: fear → surprise fell from 12.63% to 8.27%, moving further from the reported human rate of 27.66%, while angry → disgust remained uncommon (0.94% vs. 10.35%; Krumhuber et al., 2021).

## Research questions

1. How do augmentation, class weighting, training duration, and learning-rate scheduling affect SmallCNN performance?
2. How does an ImageNet-pretrained ResNet18 compare with SmallCNN, including on evaluation images without exact cross-split duplicates?
3. How do their error patterns differ, and where do they overlap with or diverge from reported human facial-expression confusions?

## Data and evaluation

FER2013 contains 35,887 grayscale facial images (48 × 48 pixels) across seven expression labels. The image-folder distribution used here was split into 25,120 training, 3,589 validation, and 7,178 test images. Validation was sampled from the original training folder with class stratification and seed 42. See [Data Card](data_card.md) for class counts, preprocessing, provenance limitations, and the duplicate audit.

Exact pixel duplicates were identified using SHA-1 hashes of the standardized grayscale images. Clean validation excludes 258 images with a matching training image (3,331 remain). Clean test excludes 568 images with a match in training or validation (6,610 remain). These are evaluation subsets, not newly collected independent datasets; training data was not deduplicated.

## Models and experimental design

- **SmallCNN:** three convolutional blocks with batch normalization, ReLU and max pooling, followed by a dropout-regularized classifier.
- **ResNet18:** ImageNet-pretrained model adapted to grayscale input by repeating channels, resizing to 96 × 96, applying ImageNet normalization, and replacing the classification head with seven outputs.
- **V1:** four 10-epoch SmallCNN runs (seed 42), crossing augmentation with inverse-frequency weighting.
- **V2:** three SmallCNN configurations (30 epochs) and one ResNet18 configuration (15 epochs), each trained with seeds 42, 1 and 2. Adam, batch size 64, and weight decay 0.0001 were used; initial learning rates were 0.001 for SmallCNN and 0.0001 for ResNet18. The plateau scheduler (PyTorch ReduceLROnPlateau, mode max, factor 0.5, patience 2) halves the learning rate after three consecutive epochs without an improvement in validation accuracy. Checkpoints were selected by validation accuracy.

## Results

### V1: initial 2 × 2 comparison

| Setting | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Inverse-frequency weights | 32.66% | 0.1893 |
| Weights + augmentation | 31.96% | 0.1755 |
| No weights | 51.77% | 0.4042 |
| No weights + augmentation | 48.51% | 0.3588 |

The inverse-frequency weighted runs performed poorly under the initial training setup. Removing weighting improved validation accuracy by 19.11 percentage points without augmentation. The selected V1 unweighted model achieved 51.43% test accuracy and 0.398 test macro-F1. This was an earlier evaluation of the same test set used in V2.

### V2: multi-seed validation results

Mean ± sample standard deviation across seeds 42, 1 and 2. Accuracy is expressed as a percentage; macro-F1 is on a 0–1 scale.

| Setting | Validation accuracy | Validation macro-F1 | Clean validation accuracy |
|---|---:|---:|---:|
| SmallCNN, unweighted, 30 epochs | 57.09 ± 0.31% | 0.4820 ± 0.0211 | 55.63 ± 0.41% |
| SmallCNN, unweighted + plateau | 58.11 ± 0.29% | 0.4829 ± 0.0068 | 56.65 ± 0.44% |
| SmallCNN, sqrt weights + plateau | 56.06 ± 0.38% | 0.5052 ± 0.0380 | 54.57 ± 0.15% |
| ResNet18, unweighted + plateau | **66.85 ± 0.42%** | **0.6565 ± 0.0017** | **64.58 ± 0.47%** |

![Validation accuracy across runs](figures/val_accuracy_all_runs.svg)

Longer training improved SmallCNN accuracy: the unweighted 30-epoch run used the same settings as the V1 unweighted run and reproduced its first 10 epochs exactly, so the gain (51.77% to 57.43% for seed 42) comes from the additional epochs. Adding the plateau scheduler gave a further 1.02-point mean improvement, consistent across all three seeds. Square-root weighting yielded lower accuracy but a higher mean macro-F1 than the unweighted scheduled SmallCNN, suggesting a class-level performance trade-off rather than a universal disadvantage of weighting. However, this advantage was unstable across seeds (macro-F1 0.468–0.544; disgust recall 0.04–0.49), and one seed fell below the unweighted setting. ResNet18 achieved the highest mean validation and clean-validation accuracy among the tested configurations.

### V2: final test comparison

The highest-accuracy SmallCNN setting and ResNet18 were evaluated across all three seeds, rather than selecting a single favorable seed.

| Metric | SmallCNN + plateau | ResNet18 + plateau |
|---|---:|---:|
| Test accuracy | 56.94 ± 0.66% | **65.45 ± 0.30%** |
| Clean test accuracy | 55.03 ± 0.73% | **62.99 ± 0.30%** |
| Test macro-F1 | 0.4738 ± 0.0127 | **0.6420 ± 0.0076** |
| Clean test macro-F1 | 0.4521 ± 0.0131 | **0.5996 ± 0.0101** |

ResNet18 improved mean full-test accuracy by 8.51 percentage points and clean-test accuracy by 7.96 percentage points relative to the V2 SmallCNN comparator. Its advantage persisted after filtering exact cross-split duplicates. However, the comparison changes architecture, initialization, learning rate and training duration together; it is not an isolated estimate of the effect of architecture or pretraining.

### Error analysis (RQ3)

The following recalls are means across the three seeds on the full validation set, calculated from row-normalized confusion matrices.

| Expression | SmallCNN + plateau | ResNet18 + plateau |
|---|---:|---:|
| Angry | 41.08% | 59.39% |
| Disgust | 0.00% | 58.79% |
| Fear | 32.23% | 51.82% |
| Happy | 81.60% | 85.33% |
| Neutral | 57.06% | 60.87% |
| Sad | 54.25% | 55.96% |
| Surprise | 75.17% | 80.72% |

ResNet18 reduced angry → sad (25.52% to 12.83%), fear → sad (27.60% to 17.51%), and disgust → angry (58.79% to 20.00%). Disgust recall increased from 0% to 58.79%, although angry → disgust remained uncommon (0.94%). These results show that error patterns change with model configuration and do not necessarily reflect human perceptual similarity.

See [Literature Comparison](literature_comparison.md) for the comparison with human perception studies, including the limitations of comparing different stimuli and label sets.

## Reproducibility

Use Python 3.12 and install the pinned dependencies:

```bash
pip install -r requirements.txt
```

Obtain the same FER2013 image-folder distribution separately. Arrange it under `data/train/<class>/` and `data/test/<class>/`. On a fresh unsplit copy only, run the validation split script. Preserve the committed manifest for comparison before regenerating it.

```bash
python src/split_validation.py
python src/load_data.py
python src/check_images.py
python src/make_manifest.py
```

To reproduce the V1 runs (10 epochs, seed 42):

```bash
python src/train_baseline.py
python src/train_experiment.py --augment
python src/train_experiment.py --no-class-weights
python src/train_experiment.py --augment --no-class-weights
```

To reproduce the V2 training configurations in a separate working copy without existing run outputs:

```bash
for seed in 42 1 2; do
  python src/train_experiment.py --no-class-weights --epochs 30 --seed "$seed"
  python src/train_experiment.py --no-class-weights --epochs 30 --scheduler plateau --seed "$seed"
  python src/train_experiment.py --weight-mode sqrt --epochs 30 --scheduler plateau --seed "$seed"
  python src/train_experiment.py --model resnet18 --no-class-weights --epochs 15 --scheduler plateau --lr 0.0001 --seed "$seed"
done
```

The pretrained model requires an initial weights download. Smoke runs (`--smoke`) use separate output directories, and existing full-run metrics are protected against accidental overwrite. Checkpoints are generated locally and are not included in the public repository.

```bash
python src/evaluate_val.py
python src/summarize_experiments.py
python src/compare_errors.py
```

The test results are already recorded. Do not use the test set for further model selection or repeatedly rerun evaluation to improve reported results. `src/evaluate_test.py` records the final settings and protects existing per-run test metrics by default.

## Repository outputs

- [Per-run results](results/summary.csv) and [multi-seed validation summary](results/summary_by_setting.csv)
- [Clean-validation results](results/val_clean_summary.csv) and [test summary](results/test_summary.csv)
- [Per-class recall comparison](results/error_comparison_recall.csv) and [pairwise confusion comparison](results/error_comparison_pairs.csv)
- [Split manifest](splits/manifest.csv), [duplicate audit](splits/duplicates.csv), and [figures](figures/)

## Limitations and next steps

The test set was evaluated during V1 before V2 development. V2 settings were selected using validation results according to the experiment protocol, but the final test is not a previously unseen benchmark. Clean-subset evaluation addresses exact pixel duplicates only; near-duplicates and identity overlap may remain, and checkpoint selection used the original validation set. Three seeds quantify some run-to-run variability, not independent dataset-level uncertainty. Labels can be ambiguous, classes are imbalanced, and demographic coverage is not established. Future work should use a deduplicated, independently held-out dataset, investigate class weighting and pretraining under matched training conditions, and compare human and model responses on shared stimuli.

This project classifies dataset expression labels, not a person's actual emotional state. It is not intended for clinical inference, diagnosis, surveillance, or consequential decisions about people.

## Use of AI assistance

This project is part of my independent study of deep learning and computer vision, inspired by Stanford’s CS231n course project guidelines.

I developed my own approach and worked on the implementation, using ChatGPT and Claude to clarify unfamiliar concepts, review code, troubleshoot errors, and explore potential improvements. I used their feedback to guide my revisions and test the implementation. AI also assisted with reviewing experimental interpretations and improving project documentation. Several training, evaluation and analysis scripts were drafted with Claude; I ran, checked and tested all code and results.
