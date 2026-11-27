"""
Clasificador por heuristica: sin modelo entrenado.

Mide luminancia y varianza de la imagen y decide OK/defectuosa con dos
umbrales fijos. No hay red neuronal aca: el puntaje que devuelve es un
numero 0-1 de la heuristica, no una probabilidad calibrada.
"""

import time

import numpy as np


class DefectClassifier:
    """Heuristica de luminancia/varianza, solo para el prototipo."""

    def __init__(self, architecture="heuristic", num_classes=2):
        self.architecture = architecture
        self.num_classes = num_classes
        self.classes = ["ok_conforme", "def_defectuoso"]

    def predict(self, img_rgb):
        """Devuelve veredicto, puntaje y la latencia real medida."""
        start = time.perf_counter()

        gray = np.mean(img_rgb, axis=2)
        variance = float(np.var(gray))
        min_val = float(np.min(gray))

        # umbrales de la heuristica: zonas muy oscuras o mucha varianza
        has_anomaly = min_val < 35 or variance > 3200

        if has_anomaly:
            margin = max((35 - min_val) / 35, (variance - 3200) / 3200)
            defect_score = float(np.clip(0.55 + 0.45 * min(margin, 1.0), 0.55, 0.99))
            ok_score = 1.0 - defect_score
            label = "def_defectuoso"
        else:
            margin = min((min_val - 35) / 35, (3200 - variance) / 3200)
            ok_score = float(np.clip(0.55 + 0.45 * max(margin, 0.0), 0.55, 0.99))
            defect_score = 1.0 - ok_score
            label = "ok_conforme"

        latency_ms = (time.perf_counter() - start) * 1000.0

        return {
            "prediction": label,
            "confidence": defect_score if label == "def_defectuoso" else ok_score,
            "probabilities": {
                "ok_conforme": ok_score,
                "def_defectuoso": defect_score,
            },
            "latency_ms": round(latency_ms, 2),
            "architecture": self.architecture,
            "method": "luminance-variance heuristic (no trained model)",
        }
