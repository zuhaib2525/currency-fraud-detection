import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main


def noise(rng):
    return np.where(rng.random((256, 256)) < 0.5, 0, 255).astype(np.uint8)


def test_strong_edges_saturate_instead_of_wrapping(tmp_path):
    path = str(tmp_path / "noise.png")
    cv2.imwrite(path, noise(np.random.default_rng(3)))

    processed, _, laplacian = main.ImagePreprocessor().preprocess(path)
    exact = np.abs(cv2.Laplacian(processed, cv2.CV_64F))
    assert exact.max() > 255
    assert np.array_equal(laplacian, np.minimum(exact, 255))


def test_cross_validation_never_scales_with_the_validation_fold(monkeypatch):
    fitted_on = []
    original = StandardScaler.fit

    def fit(self, X, *args, **kwargs):
        fitted_on.append(len(X))
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", fit)
    X = np.random.default_rng(0).normal(size=(50, 15))
    main.CurrencyDetector().train(X, np.tile([0, 1], 25))
    # Five folds of 40 training rows, then the final model on all 50.
    assert fitted_on == [40] * 5 + [50]


def test_script_scores_the_held_out_images(tmp_path):
    rng = np.random.default_rng(1)
    rows = ["image_path,label"]
    for i in range(50):
        label = i % 2
        image = noise(rng) if label else np.full((256, 256), 100 + i, np.uint8)
        cv2.imwrite(str(tmp_path / f"{i}.png"), image)
        rows.append(f"{i}.png,{label}")
    (tmp_path / "dataset.csv").write_text("\n".join(rows) + "\n")

    run = subprocess.run([sys.executable, str(ROOT / "main.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "Held-out test set (10 images)" in run.stdout
    # The two generated classes are trivially different, so anything but a clean split is a bug.
    assert "[[5 0]\n [0 5]]" in run.stdout

    with open(tmp_path / "model.pkl", "rb") as f:
        model = pickle.load(f)
    assert model.predict(np.zeros((1, 15))).shape == (1,)
