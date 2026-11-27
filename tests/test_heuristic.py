"""Tests minimos del prototipo: heuristica, heatmap y validacion de uploads."""

import numpy as np

from backend.app import MAX_UPLOAD_BYTES, validate_upload
from backend.heuristic_heatmap import HeuristicHeatmap
from backend.model import DefectClassifier


def _img(value, size=64):
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_ok_on_bright_uniform_image():
    res = DefectClassifier().predict(_img(200))
    assert res["prediction"] == "ok_conforme"
    assert 0.5 <= res["confidence"] <= 1.0
    assert res["method"].startswith("luminance-variance")
    assert res["latency_ms"] >= 0


def test_defect_on_dark_image():
    res = DefectClassifier().predict(_img(10))
    assert res["prediction"] == "def_defectuoso"
    assert res["probabilities"]["def_defectuoso"] > 0.5


def test_defect_on_noisy_image():
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    res = DefectClassifier().predict(noisy)
    assert res["prediction"] == "def_defectuoso"


def test_heatmap_peak_inside_image():
    img = _img(200)
    img[30, 40] = [0, 0, 0]
    out = HeuristicHeatmap().heuristic_heatmap(img)
    x, y = out["peak_hotspot"]
    assert 0 <= x < 64 and 0 <= y < 64
    assert out["annotated_image"].shape == img.shape
    assert "not Grad-CAM" in out["method"]


def test_overlay_keeps_shape():
    img = _img(150)
    cam = np.zeros((32, 32), dtype=np.float32)
    cam[10, 10] = 1.0
    out, _, _ = HeuristicHeatmap().overlay_heatmap(img, cam)
    assert out.shape == img.shape


def test_validate_upload_rejects_non_image():
    assert validate_upload("text/plain", 100) is not None
    assert validate_upload(None, 100) is not None


def test_validate_upload_rejects_oversize():
    assert validate_upload("image/png", MAX_UPLOAD_BYTES + 1) is not None


def test_validate_upload_accepts_image():
    assert validate_upload("image/jpeg", 1024) is None
