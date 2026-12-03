# facial-expression-recognition

An independent computer vision project exploring facial expression classification and error analysis using deep learning.

## Results

Validation set: 3,589 images (stratified split, seed 42). Test set (7,178 images) evaluated once, after model selection, on the selected no-weights run: test accuracy 0.5143 (validation 0.5177).

| Run | Best validation accuracy | Best epoch | Macro-F1 |
| --- | --- | --- | --- |
| Baseline: class weights, no augmentation | 0.3266 | 3 | 0.189 |
| + Data augmentation | 0.3196 | 5 | 0.176 |
| No class weights | 0.5177 | 10 | 0.404 |
| + Data augmentation, no class weights | 0.4851 | 9 | 0.359 |

Baseline per-class recall: happy 0.85, surprise 0.70, fear 0.21, neutral 0.03, angry 0.00, disgust 0.00, sad 0.00. The model underfits: it predicts happy for most validation faces, including 77% of angry and 80% of sad images (see `results/baseline_confusion.csv`). Later epochs fell back to ~0.25 validation accuracy while training accuracy stayed near 0.25.

Data augmentation did not help (0.3196 at epoch 5); the model still predicted happy for 76% of validation images, and neutral, sad and disgust stayed at 0. Removing the class weights helped substantially (0.5177 at epoch 10): neutral recall rose to 0.53, sad to 0.49, and predictions spread across classes, though disgust was still never predicted. The no-weights run was still improving at epoch 10, so more epochs may help further.

## Discussion

The 2x2 comparison isolates two factors. Removing inverse-frequency class weights drove the improvement: validation accuracy rose from 0.3266 to 0.5177 without augmentation (+0.191) and from 0.3196 to 0.4851 with it (+0.166). Augmentation (horizontal flip, +/-10 degree rotation, +/-4 px shift) did not help in either case. Macro-F1 tells the same story: 0.189 (baseline), 0.176 (augmentation), 0.404 (no weights), 0.359 (augmentation + no weights). The selected run (no weights, no augmentation) scored 0.5143 on the one-time test evaluation, close to its 0.5177 validation accuracy, so the ranking generalizes beyond the validation split.

Errors concentrate in a few pairs. On validation, the selected run's largest confusions are angry -> sad (186 of 499, 37.3%), fear -> sad (169 of 512, 33.0%), and sad -> neutral (161 of 604, 26.7%). Disgust — 381 of 25,120 training images (1.5%) — was never predicted in any run. The model still underfits (final training accuracy 0.47), and validation accuracy was still rising at epoch 10, so more epochs or capacity may help. See literature_comparison.md for how these errors compare with reported human confusion patterns (qualitative comparison only; stimuli and label sets differ).

Future work: longer training; addressing disgust (more data, or synthetic augmentation as proposed in the project plan); testing human observers on FER2013 images for a shared-stimulus comparison.

This conclusion is scoped to this setup (learning rate 0.001, a single seed, disgust weight 9.4): the weighted runs underfit, so the result shows weighting did not help here, not that class weighting never helps.

## Reproduce

```bash
python src/train_baseline.py --smoke   # 1 epoch, small subset
python src/train_baseline.py           # full run, 10 epochs
python src/train_experiment.py --augment --smoke
python src/train_experiment.py --augment
python src/train_experiment.py --no-class-weights --smoke
python src/train_experiment.py --no-class-weights
python src/analyze_errors.py --csv results/baseline_confusion.csv
python src/evaluate_test.py           # one-time test evaluation, after model selection (do not rerun)
```

## Limitations

- Label noise: FER2013 labels were collected from web image search and contain ambiguous and mislabeled examples; some errors reflect label ambiguity, not model failure. No label-noise percentage is reported without a reliable source.
- Class imbalance: disgust is 381 of 25,120 training images (1.5%), with 55 validation and 111 test images; it was never predicted in any run.
- Single test use: the test set was evaluated once, after model selection, on the selected run only (0.5143). Test results were not used to pick another model or retrain.
- Stimuli: static 48x48 grayscale images; results may not generalize to real-world images, color or dynamic expressions, or different populations. Demographic coverage of FER2013 is not documented here.
- Capacity: one small CNN, one seed (42), 10 epochs on CPU; the model underfits, so results are a lower bound on what larger training could reach, not a ceiling for the task.
- Scope: facial-expression categories do not necessarily represent a person's actual emotional state. Nothing here supports clinical inference, diagnosis, or decisions about people.
