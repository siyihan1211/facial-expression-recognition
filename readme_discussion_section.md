# README updates: Discussion section + replacement Limitations

## 1. New "Discussion" section — insert between "Results" and "Reproduce"

```markdown
## Discussion

The 2x2 comparison isolates two factors. Removing inverse-frequency class weights drove the improvement: validation accuracy rose from 0.3266 to 0.5177 without augmentation (+0.191) and from 0.3196 to 0.4851 with it (+0.166). Augmentation (horizontal flip, +/-10 degree rotation, +/-4 px shift) did not help in either case. Macro-F1 tells the same story: 0.189 (baseline), 0.176 (augmentation), 0.404 (no weights), 0.359 (augmentation + no weights). The selected run (no weights, no augmentation) scored 0.5143 on the one-time test evaluation, close to its 0.5177 validation accuracy, so the ranking generalizes beyond the validation split.

Errors concentrate in a few pairs. On validation, the selected run's largest confusions are angry -> sad (186 of 499, 37.3%), fear -> sad (169 of 512, 33.0%), and sad -> neutral (161 of 604, 26.7%). Disgust — 381 of 25,120 training images (1.5%) — was never predicted in any run. The model still underfits (final training accuracy 0.47), and validation accuracy was still rising at epoch 10, so more epochs or capacity may help. See literature_comparison.md for how these errors compare with reported human confusion patterns (qualitative comparison only; stimuli and label sets differ).

Future work: longer training; addressing disgust (more data, or synthetic augmentation as proposed in the project plan); testing human observers on FER2013 images for a shared-stimulus comparison.
```

## 2. Replacement "Limitations" section — replaces the current short Limitations block

```markdown
## Limitations

- Label noise: FER2013 labels were collected from web image search and contain ambiguous and mislabeled examples; some errors reflect label ambiguity, not model failure. No label-noise percentage is reported without a reliable source.
- Class imbalance: disgust is 381 of 25,120 training images (1.5%), with 55 validation and 111 test images; it was never predicted in any run.
- Single test use: the test set was evaluated once, after model selection, on the selected run only (0.5143). Test results were not used to pick another model or retrain.
- Stimuli: static 48x48 grayscale images; results may not generalize to real-world images, color or dynamic expressions, or different populations. Demographic coverage of FER2013 is not documented here.
- Capacity: one small CNN, one seed (42), 10 epochs on CPU; the model underfits, so results are a lower bound on what larger training could reach, not a ceiling for the task.
- Scope: facial-expression categories do not necessarily represent a person's actual emotional state. Nothing here supports clinical inference, diagnosis, or decisions about people.
```
