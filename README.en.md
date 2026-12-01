# ✋ Finger-counting classifier with a CNN from scratch

[Versión en español](README.md)

Convolutional network that recognises how many fingers (0–5) a hand is showing. Trained from scratch with Keras, with only **34,192 parameters**.

**Result: 99.72% validation accuracy** (718 of 720 images). The only two errors confuse 5 fingers with 4.

## Data
3,600 grayscale 128×128 images in 6 classes: 2,880 for training and 720 for validation. The dataset is not included in the repository.

## Model
`Conv2D` + `AvgPool2D` blocks with decreasing filters, followed by `Flatten`, `Dense(30)` and a 6-class `softmax` output. A fourth convolutional block reduces the size before the dense layers.

- Adam optimiser and `categorical_crossentropy`
- 20 epochs, batch size of 16

## Results
![Training curves](images/curvas.png)

![Confusion matrix](images/matriz_confusion.png)

## Files
- `train_dedos_fernandoyucsan.ipynb`: loading, training, evaluation and saving of the model
- `classify_fernandoyucsan_dedos.ipynb`: classifies a new image

To run them, place the dataset in `dedos/` with one folder per class and adjust the path where the model is saved. Requires TensorFlow, scikit-learn, NumPy and Matplotlib.

## Limitations
- There is no independent test set: the metric is from validation.
- The split is random by image, so similar images may be in both sets. Testing with other hands and backgrounds would be needed to measure generalisation.
