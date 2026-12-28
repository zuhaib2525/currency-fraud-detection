import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
