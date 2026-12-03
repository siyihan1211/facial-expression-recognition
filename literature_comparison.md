# Comparing Model Errors with Reported Human Confusion Patterns

## Research question

Which facial-expression categories does a small CNN confuse most often on FER2013, and how do those errors compare with reported patterns of human expression confusion?

## What the model did

Four training runs form a 2x2 comparison (data augmentation on/off x inverse-frequency class weights on/off). Same model, seed (42), split, optimizer, and 10 epochs; only the flagged change differs. Validation: 3,589 images. The selected run (no class weights, no augmentation) was then evaluated once on the untouched test set (7,178 images).

| Run | Best val acc | Best epoch | Macro-F1 (val) |
| --- | --- | --- | --- |
| Baseline: class weights, no augmentation | 0.3266 | 3 | 0.189 |
| + Data augmentation | 0.3196 | 5 | 0.176 |
| No class weights | 0.5177 | 10 | 0.404 |
| Augmentation + no class weights | 0.4851 | 9 | 0.359 |
| Selected run on test (one-time) | 0.5143 | — | — |

Removing the class weights drove the gain (+0.191 without augmentation, +0.166 with it). Augmentation did not help in either case (-0.007 with weights, -0.033 without). Test accuracy (0.5143) is close to validation accuracy (0.5177), so the validation ranking was not an artifact of split-specific tuning.

## The model's confusion pattern (selected run, validation)

Per-class recall: happy 0.87, surprise 0.69, neutral 0.53, sad 0.49, fear 0.21, angry 0.13, disgust 0.00. Test recalls are close to these (happy 0.88, surprise 0.65, neutral 0.55, sad 0.49, fear 0.17, angry 0.13, disgust 0.00), so the pattern is stable across splits.

Largest confusions (validation, share of the true class):

| True -> predicted | Count | Share |
| --- | --- | --- |
| angry -> sad | 186 | 37.3% |
| fear -> sad | 169 | 33.0% |
| sad -> neutral | 161 | 26.7% |
| neutral -> happy | 142 | 22.9% |
| neutral -> sad | 119 | 19.2% |
| sad -> happy | 95 | 15.7% |
| angry -> neutral | 94 | 18.8% |
| fear -> surprise | 67 | 13.1% |

Two structural facts dominate. First, the model over-predicts the frequent categories (happy: 1,210 predictions vs 902 true; sad: 841 vs 604; neutral: 711 vs 621) and under-predicts angry (155 vs 499), fear (303 vs 512), and disgust (0 vs 55). The three largest errors all end in sad or neutral. Second, disgust is never predicted at all: its column total is 0 in this run's matrix (and in the augmentation + no-weights matrix), although disgust is only 381 of 25,120 training images (1.5%). Disgust recall is 0.00 in all four runs.

Confusions are asymmetric: angry -> sad (37.3%) far exceeds sad -> angry (3.3%), and sad -> neutral (26.7%) exceeds neutral -> sad (19.2%). Fear -> surprise (13.1%) and surprise -> fear (13.9%) occur at similar rates.

## What the human literature reports

Scope note: this comparison is qualitative. It rests on the published findings re-checked for this project, not on re-extracted confusion tables, so no specific human confusion percentages are quoted. The stimulus sets also differ from FER2013 (see below), so the comparison is exploratory, not a head-to-head benchmark.

- Du & Martinez (2011) studied six emotions (no neutral) in static, lab-posed images shown at decreasing resolution. Recognition held up until images shrank below about 20x30 pixels; happiness was the most robust category. Each expression was confused with only a small set of alternatives, and the confusion was asymmetric — mistaking A for B did not imply mistaking B for A — with the pattern stable across resolutions and not explained by similarity of muscle activation.
- Krumhuber and colleagues (2020) validated 14 databases of DYNAMIC facial expressions (six basic emotions, posed and spontaneous). More prototypical displays were recognized more accurately; posed expressions were judged more accurately and as more intense, but less natural, than spontaneous ones. A related 2020 analysis of dynamic face movements reported that fear and surprise are often confused with each other, as are anger and disgust, and that distinct facial action units disambiguate each pair (brow lowering and lip stretching mark fear; brow raising and jaw drop mark surprise).
- Dupre, Krumhuber, Kuster, & McKeown (2020) compared eight commercial automatic classifiers with human observers on 937 dynamic videos (posed and spontaneous, six emotions). Human observers reached 72% accuracy; the classifiers ranged from 48% to 62%, and all systems did worse on spontaneous than posed displays.

## Comparison

Points of contact. (1) Happiness is the easiest category on both sides: the most robust under resolution loss in Du & Martinez, and the model's best class (recall 0.87 validation, 0.88 test). (2) Fear-surprise confusability appears in the model too: 13.1% of fear images were called surprise on validation, and surprise -> fear occurred at a similar rate (13.9%). (3) Confusion is asymmetric in the model as in the human data: angry -> sad (37.3%) far exceeds sad -> angry (3.3%), and sad -> neutral (26.7%) exceeds neutral -> sad (19.2%).

Divergences, and why they are expected. (1) The model's dominant errors run toward sad and neutral — frequent, low-intensity categories — and include a class that is never predicted at all (disgust). That is a signature of class imbalance and loss optimization on a noisy web-scraped label set, not a perceptual similarity structure. (2) The classic human pair anger-disgust does not appear in the model: angry -> disgust is 0, because disgust is never predicted. The model therefore cannot show the anger-disgust confusability reported for humans. (3) The label sets differ: FER2013 adds neutral, which absorbs many of the model's errors (sad -> neutral is its third-largest confusion), while the six-emotion human studies have no neutral category. (4) The stimuli differ: static 48x48 grayscale web images vs. lab-posed or dynamic video; human recognition benefits from motion and high resolution, neither of which the model receives.

## Limitations of this comparison

- No shared stimulus set: humans were not tested on FER2013 images, and the model was not tested on the lab stimuli.
- No re-extracted human confusion tables: specific human rates are not quoted.
- FER2013 labels are noisy and imbalanced; some model "errors" are label ambiguity, not model failure.
- One small CNN, one seed, CPU training, 10 epochs; the model underfits (final training accuracy 0.47, below validation accuracy), so its error pattern partly reflects limited capacity, not only task difficulty.

## What would strengthen the comparison

Read the full confusion tables from Du & Martinez (2011) and Krumhuber et al. (2020) and compare pair by pair; test human observers on a FER2013 sample; add dynamic stimuli; train longer or with more capacity; address disgust with more data (e.g., targeted collection or, as future work, synthetic augmentation) and re-check whether anger-disgust confusion appears once disgust is predicted at all.

## References

- Du, S., & Martinez, A. M. (2011). The resolution of facial expressions of emotion. Journal of Vision, 11(13), 24. https://doi.org/10.1167/11.13.24
- Krumhuber, E. G., et al. (2021). Human and machine validation of 14 databases of dynamic facial expressions. Behavior Research Methods, 53(2), 686-701. https://doi.org/10.3758/s13428-020-01443-y
- Dupre, D., Krumhuber, E. G., Kuster, D., & McKeown, G. J. (2020). A performance comparison of eight commercially available automatic classifiers for facial affect recognition. https://doras.dcu.ie/id/document/30912
- Distinct face movements boost recognition of facial expressions of emotions. (2020). Journal of Vision, Vision Sciences Society Annual Meeting Abstract. https://jov.arvojournals.org/article.aspx?articleid=2770974
