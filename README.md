# facial-expression-recognition

An independent computer vision project exploring facial expression classification and error analysis using deep learning.

## Results

Validation set: 3,589 images (stratified split, seed 42). Test set (7,178 images) evaluated once, after model selection, 
on the selected no-weights run: test accuracy 0.5143 (validation 0.5177).

| Run | Best validation accuracy | Best epoch |
| --- | --- | --- |
| Baseline: class weights, no augmentation | 0.3266 | 3 |
| + Data augmentation | 0.3196 | 5 |
| No class weights | 0.5177 | 10 |
| + Data augmentation, no class weights | 0.4851 | 9 |


Baseline per-class recall: happy 0.85, surprise 0.70, fear 0.21,
neutral 0.03, angry 0.00, disgust 0.00, sad 0.00. The model
underfits: it predicts happy for most validation faces, including
77% of angry and 80% of sad images (see
`results/baseline_confusion.csv`). Later epochs fell back to ~0.25
validation accuracy while training accuracy stayed near 0.25.

Data augmentation did not help (0.3196 at epoch 5); the model
still predicted happy for 76% of validation images, and neutral,
sad and disgust stayed at 0. Removing the class weights helped
substantially (0.5177 at epoch 10): neutral recall rose to 0.53,
sad to 0.49, and predictions spread across classes, though
disgust was still never predicted. The no-weights run was still
improving at epoch 10, so more epochs may help further.

## Reproduce

```bash
python src/train_baseline.py --smoke   # 1 epoch, small subset
python src/train_baseline.py           # full run, 10 epochs
python src/train_experiment.py --augment --smoke
python src/train_experiment.py --augment
python src/train_experiment.py --no-class-weights --smoke
python src/train_experiment.py --no-class-weights
python src/analyze_errors.py --csv results/baseline_confusion.csv
```

## Limitations

Label noise, class imbalance (disgust is ~1.5% of training data),
and the gap between FER2013 and real-world images. An expression
visible in an image is not a read of a person's inner state; nothing
here supports clinical inference or decisions about people.
