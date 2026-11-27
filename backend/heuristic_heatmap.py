"""
Heatmap por heuristica. Esto NO es Grad-CAM.

No hay red ni gradientes: se dibuja un blob gaussiano centrado en el
pixel mas oscuro de la imagen, que es donde la heuristica vio algo raro.
Sirve para visualizar, no para explicar un modelo.
"""

import numpy as np

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

from PIL import Image


class HeuristicHeatmap:
    def __init__(self):
        pass

    def overlay_heatmap(self, original_img, cam, alpha=0.6):
        """Pinta el mapa de calor normalizado sobre la imagen original."""
        h, w = original_img.shape[:2]

        if HAS_OPENCV:
            cam_resized = cv2.resize(cam, (w, h))
            heatmap_uint8 = np.uint8(255 * cam_resized)
            color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)
            output = cv2.addWeighted(original_img, 1.0 - alpha, color_heatmap, alpha, 0)
            return output, color_heatmap, cam_resized
        else:
            cam_img = Image.fromarray(np.uint8(255 * cam)).resize((w, h), Image.Resampling.BILINEAR)
            cam_norm = np.array(cam_img, dtype=np.float32) / 255.0

            color_heatmap = np.zeros((h, w, 3), dtype=np.uint8)
            color_heatmap[:, :, 0] = np.clip(1.5 - np.abs(4.0 * cam_norm - 3.0), 0, 1) * 255
            color_heatmap[:, :, 1] = np.clip(1.5 - np.abs(4.0 * cam_norm - 2.0), 0, 1) * 255
            color_heatmap[:, :, 2] = np.clip(1.5 - np.abs(4.0 * cam_norm - 1.0), 0, 1) * 255

            output = np.uint8(original_img * (1.0 - alpha) + color_heatmap * alpha)
            return output, color_heatmap, cam_norm

    def heuristic_heatmap(self, img_rgb, center=None):
        """Blob gaussiano sobre el pixel mas oscuro (o el centro dado)."""
        h, w = img_rgb.shape[:2]
        if center is None:
            gray = np.mean(img_rgb, axis=2)
            peak_y, peak_x = np.unravel_index(np.argmin(gray), gray.shape)
            cx, cy = int(peak_x), int(peak_y)
        else:
            cx, cy = center

        radius = int(min(w, h) * 0.16)
        y_coords, x_coords = np.ogrid[:h, :w]
        dist_sq = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
        cam = np.exp(-dist_sq / (2.0 * (radius ** 2)))

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        output, color_map, _ = self.overlay_heatmap(img_rgb, cam)

        peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
        return {
            "annotated_image": output,
            "heatmap": color_map,
            "peak_hotspot": (int(peak_x), int(peak_y)),
            "method": "gaussian blob on darkest pixel (not Grad-CAM)",
        }
