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

One-time test evaluation of the selected run (no class weights, no augmentation): accuracy 0.5143, macro-F1 0.398.

The unweighted runs did far better than the weighted ones (+0.191 without augmentation, +0.166 with it). In this setup (lr 0.001, one seed, disgust weight 9.42), the weighted runs failed to train: training loss stayed at 1.85-1.94, close to chance for seven classes (ln 7 = 1.95). So the result shows that these weighted runs did not learn, not that class weighting cannot help in general. Augmentation did not help in either case (-0.007 with weights, -0.033 without). Test accuracy (0.5143) is close to validation accuracy (0.5177), so the selected model's validation estimate was not optimistic. Only this run was tested, so the test result does not confirm the ranking of the other three.

## The model's confusion pattern (selected run, validation)

Per-class recall: happy 0.87, surprise 0.69, neutral 0.53, sad 0.49, fear 0.21, angry 0.13, disgust 0.00. Test recalls are close to these (happy 0.88, surprise 0.65, neutral 0.55, sad 0.49, fear 0.17, angry 0.13, disgust 0.00), so the pattern is stable across splits.

Largest confusions (validation, share of the true class, ordered by count):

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

On test, the same three pairs lead: angry -> sad 40.3%, fear -> sad 31.3%, sad -> neutral 25.3%.

Two structural facts dominate. First, the model over-predicts the frequent categories (happy: 1,210 predictions vs 902 true; sad: 841 vs 604; neutral: 711 vs 621) and under-predicts angry (155 vs 499), fear (303 vs 512), and disgust (0 vs 55). The three largest errors all end in sad or neutral. Second, disgust is never predicted: its column total is 0 in all four runs, and disgust is only 381 of 25,120 training images (1.5%). Most disgust images are called sad (31 of 55 on validation, 63 of 111 on test).

Confusions are asymmetric: angry -> sad (37.3%) far exceeds sad -> angry (3.3%), and sad -> neutral (26.7%) exceeds neutral -> sad (19.2%). Fear -> surprise (13.1%) and surprise -> fear (13.9%) occur at similar rates.

## What the human literature reports

Scope note: this comparison is qualitative. A few human confusion rates are quoted from Krumhuber et al. (2021), but full human confusion tables were not re-extracted, and the stimulus sets differ from FER2013 (see below). The comparison is exploratory, not a head-to-head benchmark.

- Du & Martinez (2011) showed face images at progressively lower resolutions. Recognition was impaired in practice only below about 20x30 pixels. Confusions between categories were asymmetric, and the asymmetry pattern was the same for female and male observers. In a follow-up with the six basic emotions plus neutral, Du & Martinez (2013) found that happiness and surprise were recognized after very short exposure times (10-20 ms), even at low resolution.
- Krumhuber, Kuster, Namba, & Skora (2021) validated 14 databases of DYNAMIC facial expressions (six basic emotions, posed and spontaneous; no neutral). Posed expressions were recognized more accurately than spontaneous ones and rated as more intense but less natural, and more prototypical facial-action configurations predicted higher recognition accuracy. Human observers in Study 1 confused fear with surprise (about 27.7% of fear stimuli) and anger with disgust (about 10.4% of anger stimuli). [CHECK these two figures against the paper's Study 1 results before publishing, then delete this note.]
- Dupre, Krumhuber, Kuster, & McKeown (2020) compared eight commercial automatic classifiers with human observers on 937 dynamic videos (posed and spontaneous, six emotions). Human observers reached 72% accuracy [CHECK this figure in the paper, then delete this note]; the classifiers ranged from 48% to 62%, and classification was consistently lower for spontaneous than for posed displays.

## Comparison

Points of contact. (1) Happiness is the easiest category on both sides: among the fastest to recognize even at low resolution in Du & Martinez (2013), and the model's best class (recall 0.87 validation, 0.88 test). (2) Fear-surprise confusability appears in the model too: 13.1% of fear images were called surprise on validation, and surprise -> fear occurred at a similar rate (13.9%). Human observers in Krumhuber et al. (2021) confused fear with surprise more often (about 27.7%), on dynamic stimuli. (3) Confusion is asymmetric in the model as in the human data: angry -> sad (37.3%) far exceeds sad -> angry (3.3%), and sad -> neutral (26.7%) exceeds neutral -> sad (19.2%).

Divergences, and why they are expected. (1) The model's dominant errors run toward sad and neutral, which are frequent, low-intensity categories, and one class is never predicted at all (disgust). That is a signature of class imbalance and loss optimization on a noisy web-collected label set, not a perceptual similarity structure. (2) The human anger-disgust confusion (about 10.4% in Krumhuber et al., 2021) cannot appear in the model: angry -> disgust is 0, because disgust is never predicted. (3) The label sets differ: FER2013 adds neutral, which absorbs many of the model's errors (sad -> neutral is its third-largest confusion), while the dynamic-database studies have no neutral category. (4) The stimuli differ: static 48x48 grayscale web images vs. lab images or dynamic video. Human recognition benefits from motion and higher resolution, neither of which the model receives.

## Limitations of this comparison

- No shared stimulus set: humans were not tested on FER2013 images, and the model was not tested on the lab stimuli.
- Only a few human confusion rates are quoted; full human confusion tables were not compared pair by pair.
- FER2013 labels are noisy and imbalanced; some model "errors" are label ambiguity, not model failure.
- One small CNN, one seed, CPU training, 10 epochs. Validation accuracy was still rising at epoch 10, so the model was likely stopped before converging, and its error pattern partly reflects limited training, not only task difficulty.

## What would strengthen the comparison

Read the full confusion tables from Du & Martinez (2011) and Krumhuber et al. (2021) and compare pair by pair; test human observers on a FER2013 sample; add dynamic stimuli; train longer or with more capacity (on a fresh held-out set, since this test set has been used); address disgust with more data (e.g., targeted collection or, as future work, synthetic augmentation) and re-check whether anger-disgust confusion appears once disgust is predicted at all.

## References

- Du, S., & Martinez, A. M. (2011). The resolution of facial expressions of emotion. Journal of Vision, 11(13), 24. https://doi.org/10.1167/11.13.24
- Du, S., & Martinez, A. M. (2013). Wait, are you sad or angry? Large exposure time differences required for the categorization of facial expressions of emotion. Journal of Vision, 13(4), 13. https://doi.org/10.1167/13.4.13
- Krumhuber, E. G., Kuster, D., Namba, S., & Skora, L. (2021). Human and machine validation of 14 databases of dynamic facial expressions. Behavior Research Methods, 53(2), 686-701. https://doi.org/10.3758/s13428-020-01443-y
- Dupre, D., Krumhuber, E. G., Kuster, D., & McKeown, G. J. (2020). A performance comparison of eight commercially available automatic classifiers for facial affect recognition. PLOS ONE, 15(4), e0231968. https://doi.org/10.1371/journal.pone.0231968
