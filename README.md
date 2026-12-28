# Currency fraud detection

A learning project that classifies banknote images as genuine or counterfeit with classical computer vision and
an ensemble of standard models. Everything is in `main.py`.

## How it works

1. **Preprocessing.** Each image is converted to grayscale, resized to 256×256, blurred, contrast-equalised with
   CLAHE and cleaned with a morphological closing. Canny edges and a Laplacian are computed from the result.
2. **Features.** Fifteen numbers per image: seven intensity statistics including entropy, three edge measures, two
   contour measures and three from the Fourier spectrum.
3. **Model.** A soft vote between XGBoost, an RBF support vector machine and a random forest, scored with
   five-fold cross-validation.

## Run it

```sh
pip install -r requirements.txt
python main.py
```

The script reads `dataset.csv`, which has the columns `image_path` and `label` (1 for genuine, 0 for
counterfeit). It holds back 20% of the images, reports precision, recall and a confusion matrix on them, and
writes the trained model to `model.pkl`.

Run the tests with `pip install pytest && pytest`. They use generated images, so they check the code and say
nothing about real banknotes.

## Limitations

- The dataset is not included, so no accuracy is reported here.
- `model.pkl` is a pickle file. Only load one that you created yourself.
