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
pip install opencv-python numpy pandas scikit-learn xgboost
python main.py
```

The script reads `dataset.csv`, which has the columns `image_path` and `label` (1 for genuine, 0 for
counterfeit), and writes the trained model to `model.pkl`.

## Limitations

- The dataset is not included, so no accuracy is reported here.
- The features are scaled before cross-validation, which leaks a little information between folds.
- A test set is split off but the script does not score it yet.
- `model.pkl` is a pickle file. Only load one that you created yourself.
