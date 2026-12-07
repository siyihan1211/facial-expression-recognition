# Comparing Model Errors with Reported Human Confusion Patterns

## Research question

Do the errors of a facial-expression classifier change as its performance improves, and which remaining confusion patterns resemble those reported in human perception research?

This analysis extends the initial SmallCNN experiments (V1) by comparing the best-accuracy V2 SmallCNN configuration with an ImageNet-pretrained ResNet18. My aim is to examine the structure of errors rather than assume that a higher classification accuracy implies more human-like perception.

## Experimental comparison

The V2 SmallCNN used unweighted loss, 30 epochs and a plateau learning-rate scheduler; ResNet18 used unweighted loss, 15 epochs, a plateau scheduler and ImageNet initialization. Both were trained on the same split with seeds 42, 1 and 2. Their initial learning rates were 0.001 and 0.0001, respectively. Because these settings differ in several ways, the comparison is not an architecture-only ablation.

| Metric (three-seed mean) | SmallCNN | ResNet18 |
|---|---:|---:|
| Validation accuracy | 58.11% | 66.85% |
| Validation macro-F1 | 0.4829 | 0.6565 |
| Clean validation accuracy | 56.65% | 64.58% |
| Test accuracy | 56.94% | 65.45% |
| Clean test accuracy | 55.03% | 62.99% |
| Test macro-F1 | 0.4738 | 0.6420 |

The pairwise analysis below uses full-validation confusion matrices, not test matrices or the clean-validation subset. Each matrix is normalized by true-class count before averaging the rates across seeds. Standard deviations are available in the corresponding result CSVs.

## Changes in error structure

| Expression | SmallCNN recall | ResNet18 recall |
|---|---:|---:|
| Angry | 41.08% | 59.39% |
| Disgust | 0.00% | 58.79% |
| Fear | 32.23% | 51.82% |
| Happy | 81.60% | 85.33% |
| Neutral | 57.06% | 60.87% |
| Sad | 54.25% | 55.96% |
| Surprise | 75.17% | 80.72% |

| True → predicted | SmallCNN | ResNet18 |
|---|---:|---:|
| Angry → sad | 25.52% | 12.83% |
| Fear → sad | 27.60% | 17.51% |
| Sad → neutral | 18.82% | 16.50% |
| Fear → surprise | 12.63% | 8.27% |
| Surprise → fear | 14.81% | 7.07% |
| Angry → disgust | 0.00% | 0.94% |
| Disgust → angry | 58.79% | 20.00% |
| Disgust → sad | 18.18% | 4.24% |

ResNet18 improved recall in every class in this comparison. The largest change was disgust, which the selected unweighted SmallCNN never predicted correctly. Anger and fear also improved considerably, while sadness improved only slightly. This suggests that some prominent errors in the initial model depended on the model and training configuration, rather than being inevitable properties of the expression categories.

The direction of confusion matters. Although the stronger model can now predict disgust, angry → disgust is still rare (0.94%), whereas disgust → angry remains much more frequent (20.00%). The two directions should not be combined or interpreted as equivalent. Human observers also show asymmetric confusions between expressions (Du & Martinez, 2011), but this qualitative similarity does not establish that the models and humans rely on the same perceptual mechanisms.

## Comparison with human perception studies

### Resolution and category difficulty

Du and Martinez (2011) examined how recognition changes when facial images are downsampled. In their experimental setting, substantial degradation generally appeared at resolutions below roughly 20 × 30 pixels. Their follow-up study (2013) found that happiness and surprise could be recognized at short exposure durations, while anger and fear generally required longer exposures. These findings provide a qualitative reference for category difficulty, not a human baseline on FER2013.

In both of my V2 models, happiness has the highest recall and surprise is also relatively well recognized. Fear and anger are more difficult. The overlap is consistent with the published findings, but it does not establish that the models use the same perceptual cues as people. Training frequency, image quality and learned features could contribute to the observed ordering.

### Fear–surprise and anger–disgust confusion

Krumhuber et al. (2021) compared human and automatic classifications on dynamic facial-expression databases. Study 1 reported human confusion rates of 27.66% for fear → surprise and 10.35% for anger → disgust. Their automatic classifier showed corresponding rates of 19.45% and 20.57%. These values are from the Study 1 confusion-rate discussion, not from the machine-only Study 2.

| Direction | Humans in Krumhuber et al. | SmallCNN | ResNet18 |
|---|---:|---:|---:|
| Fear → surprise | 27.66% | 12.63% | 8.27% |
| Angry → disgust | 10.35% | 0.00% | 0.94% |

Fear–surprise confusion is present in both of my classifiers, but its frequency decreases with ResNet18. The human-reported angry → disgust pattern remains uncommon even after disgust recall improves substantially. Higher accuracy therefore does not necessarily move individual confusion rates closer to those observed in humans. The reverse confusion (disgust → angry) is substantial in my models, but it is not equivalent to the human angry → disgust rate above.

The automatic classifier in Krumhuber et al. labeled anger as disgust more often than humans did (20.57% vs. 10.35%), whereas both of my models almost never made this error. Different automatic systems can therefore show very different confusion patterns, which supports treating any overlap with human data as configuration-specific rather than general.

### Label disagreement in FER2013

The duplicate audit provides a small, dataset-internal view of annotation ambiguity. Among 57 groups of pixel-identical images that carry conflicting labels, the most frequent pairs are fear/surprise (12 groups) and angry/sad (10 groups). The first matches the fear–surprise confusion reported for human observers; the second matches one of SmallCNN's most frequent errors (angry → sad, 25.52%). Some apparent model errors may therefore reflect genuinely ambiguous images or inconsistent labels rather than model failure alone. These counts are small and come from duplicates only, so they indicate, but do not measure, label ambiguity.

### Human and machine performance across stimuli

Dupré et al. (2020) evaluated eight commercial classifiers against human observers using 937 dynamic videos. They reported mean human true-positive performance of 72.48%, compared with approximately 48–62% across the automatic classifiers, and lower performance on spontaneous than posed expressions. This study highlights how stimulus conditions affect recognition. Its accuracy figures cannot be directly compared with the FER2013 results here because the stimuli, label sets and evaluation protocols differ.

## Interpretation and limitations

The results suggest that both dataset characteristics and model configuration can shape error patterns. The substantial improvement in disgust recall and reduction of several dominant confusions show that the initial SmallCNN errors should not be treated as a fixed representation of expression similarity. The remaining overlap with human findings is useful for generating hypotheses, not for claiming a shared cognitive mechanism.

Important limitations:

- No shared stimuli or human observer data were collected on FER2013. The cited studies use different images or dynamic video. The stimuli in Krumhuber et al. (2021) cover the six basic emotions without neutral expressions, while human observers distributed confidence ratings across eight response options, including neutral and "other emotion." These differences in stimuli and response format limit direct numerical comparison with the models' hard-label confusion matrices.
- The comparison uses a small selection of human confusion rates rather than harmonized full confusion matrices or a formal similarity test.
- The model comparison changes architecture, pretraining, initial learning rate and training duration simultaneously. It cannot identify the causal contribution of each factor.
- The full validation matrices include exact train–validation duplicates. Clean-subset accuracy provides an additional robustness check, but this pairwise analysis has not been repeated on the clean subset.
- Class imbalance, ambiguous annotations (including the 57 conflicting duplicate groups), potential near-duplicates and demographic coverage can influence model results. Three seeds on a fixed split do not establish generalizability.
- The test set was previously evaluated in V1. The final V2 evaluation should be interpreted with that history in mind.

A useful next step would be to compare human and model responses on the same independently held-out stimuli using the same seven response labels, analyze full row-normalized confusion matrices, and quantify uncertainty. A controlled comparison of pretrained and randomly initialized models under matched training conditions could also help separate the effects of pretraining and architecture.

Facial-expression classification is not equivalent to determining a person's actual emotional state, and these results do not support clinical inference.

## References

- Du, S., & Martinez, A. M. (2011). The resolution of facial expressions of emotion. *Journal of Vision, 11*(13), 24. https://doi.org/10.1167/11.13.24
- Du, S., & Martinez, A. M. (2013). Wait, are you sad or angry? Large exposure time differences required for the categorization of facial expressions of emotion. *Journal of Vision, 13*(4), 13. https://doi.org/10.1167/13.4.13
- Krumhuber, E. G., Küster, D., Namba, S., & Skora, L. (2021). Human and machine validation of 14 databases of dynamic facial expressions. *Behavior Research Methods, 53*, 686–701. https://doi.org/10.3758/s13428-020-01443-y
- Dupré, D., Krumhuber, E. G., Küster, D., & McKeown, G. J. (2020). A performance comparison of eight commercially available automatic classifiers for facial affect recognition. *PLOS ONE, 15*(4), e0231968. https://doi.org/10.1371/journal.pone.0231968

## Project results

[Per-class recall](results/error_comparison_recall.csv) · [Pairwise confusion rates](results/error_comparison_pairs.csv) · [Validation summary](results/summary_by_setting.csv) · [Test summary](results/test_summary.csv)