# project_brief.md updates — exact replacement blocks

## 1. Status line

Replace:
> Status: In progress — project design and baseline setup.

With:
> Status: Complete — all planned experiments run and test evaluated once (2026-12-01). See README.md and experiments.csv.

## 2. Dataset — splits line

Replace:
> - Reported splits: Training 28,709 / Validation 3,589 / Test 3,589.

With:
> - Splits used: Training 25,120 / Validation 3,589 / Test 7,178. Train before the validation split was 28,709; validation was carved out of train on 2026-11-25 (seed 42, stratified by class). Test is the full held-out test folder (7,178 images), evaluated once after model selection.

## 3. Planned Experiments — mark outcomes

Replace:
> 1. Data augmentation: Compare performance with and without augmentation.
>
> 2. Class weighting: Evaluate whether class weighting improves performance on underrepresented categories.
>
> 3. Transfer learning (optional): Experiment with a pretrained ResNet if time allows.

With:
> 1. Data augmentation: Done — did not help (0.3196 vs 0.3266 with weights; 0.4851 vs 0.5177 without).
>
> 2. Class weighting: Done — weighting hurt; unweighted best (0.5177 validation, 0.5143 test).
>
> 3. Transfer learning (optional): Not pursued — the 2x2 comparison answered the research question; ResNet not planned.

## 4. Evaluation and Error Analysis — comparison bullet

Replace:
> - Comparison with published research on human facial-expression confusion patterns.

With:
> - Comparison with published research on human facial-expression confusion patterns. — Done, qualitative comparison only; see literature_comparison.md.

## 5. Current Status section (end of file)

Replace:
> Current Status
>
> In progress — project design and baseline setup.
>
> Results and experimental findings will be added only after actual training and evaluation.

With:
> Current Status
>
> Complete. Four runs (2x2 augmentation x class weights) plus a one-time test evaluation. Best: no class weights, no augmentation — 0.5177 validation, 0.5143 test. Error analysis and literature comparison: see literature_comparison.md and README.md. Remaining open items: corrupted-image check (src/check_images.py) and Kaggle download details in data_card.md.

## Notes for the editor

- The Project Timeline section is a historical plan and is intentionally unchanged (it already says the milestones are planned, not claims).
- Everything else in the brief is unchanged.
