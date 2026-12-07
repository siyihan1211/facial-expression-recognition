Facial Expression Recognition — Project Brief

Draft date: October 9, 2026
Status: Experiments complete (V1 and V2). The test set was first evaluated in V1 (2026-12-01) and again for the final V2 comparison. Dataset license and redistribution terms remain open in data_card.md. See README.md and experiments.csv.

Research Question

Which facial expression categories does a small CNN confuse most often on FER2013, and how do those errors compare with reported patterns of human expression confusion?

This project focuses on classifying facial expressions in images, not inferring a person’s actual emotional state.

Dataset

* Dataset: FER2013, originally released for the 2013 Facial Expression Recognition Challenge.
* Format: 48 × 48 grayscale facial images.
* Classes (7): angry, disgust, fear, happy, sad, surprise, neutral.
* Splits used: Training 25,120 / Validation 3,589 / Test 7,178. Train before the validation split was 28,709; validation was carved out of train on 2026-11-25 (seed 42, stratified by class). Test is the full test folder of this download (7,178 images); it was evaluated in V1 and again for the final V2 comparison (see the evaluation history in data_card.md).
* Known limitations: Class imbalance, ambiguous labels, and differences between benchmark images and real-world conditions.

See data_card.md for more details.

Baseline

Train a small convolutional neural network (CNN) end-to-end.

The first goal is to establish a working data-loading, training, and evaluation pipeline, then record the first real validation accuracy in experiments.csv.

Planned Experiments

1. Data augmentation: Done. Did not help (0.3196 vs 0.3266 with weights; 0.4851 vs 0.5177 without).
2. Class weighting: Done. In V1, the weighted runs failed to train in this setup (training loss stayed near chance); the unweighted run was best (0.5177 validation, 0.5143 test). Disgust was never predicted either way. V2 also tested square-root weights; see README.md.
3. Transfer learning: Done in V2 with an ImageNet-pretrained ResNet18 (65.45 ± 0.30% test accuracy across three seeds); see README.md.

Evaluation and Error Analysis

* Validation accuracy.
* Confusion matrix.
* Per-class performance and misclassification examples.
* Comparison with published research on human facial-expression confusion patterns. Done, qualitative comparison only; see literature_comparison.md.

The main focus is understanding where the model makes mistakes, rather than maximizing accuracy alone.

Limitations

* Potential label noise and ambiguous expressions.
* Class imbalance, particularly for the disgust category.
* Limited generalizability to real-world images.
* Facial expressions do not necessarily reflect internal emotional states.
* No mental-health or clinical inference.

Project Timeline

Week 1 (October 10–16, 2026) — Initial targets

* Project brief and repository structure.
* Dataset loading and data card.
* First CNN baseline.
* Augmentation and class-weighting experiments, if time allows.
* Confusion matrix and README updates.

October 26, 2026 — Project Milestone

Aim to have an in-progress version containing:

* Project documentation and repository structure.
* Completed data card.
* At least one real baseline result.
* Initial error analysis or a clearly documented analysis plan.

These are planned milestones, not claims of completed work.

Current Status

Experiments complete. V1: four 10-epoch SmallCNN runs (2x2 augmentation x class weights); best: no class weights, no augmentation: 0.5177 validation, 0.5143 test (macro-F1 0.398). V2: longer training, learning-rate scheduling, square-root class weights and an ImageNet-pretrained ResNet18, each run with three seeds; ResNet18 reached 65.45 ± 0.30% test accuracy (62.99% on the duplicate-filtered test subset). Error analysis and literature comparison: see literature_comparison.md and README.md. Remaining open item: license and redistribution terms in data_card.md.
