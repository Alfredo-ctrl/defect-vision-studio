"""
Genera imagenes de prueba con Pillow y NumPy.

Ojo: son placeholders dibujados (circulos y lineas), no fotos reales de
piezas. Solo sirven para probar el CLI, la API y la web.
"""

from PIL import Image, ImageDraw
import numpy as np
import os

def create_samples():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    w, h = 512, 512
    cx, cy = w // 2, h // 2

    # 1. Impeller OK (Conforme)
    img_ok = Image.new("RGB", (w, h), (18, 24, 38))
    draw = ImageDraw.Draw(img_ok)

    # Cast metal body
    draw.ellipse([cx - 170, cy - 170, cx + 170, cy + 170], fill=(65, 80, 105), outline=(90, 105, 130), width=4)
    draw.ellipse([cx - 110, cy - 110, cx + 110, cy + 110], fill=(35, 45, 60), outline=(50, 65, 85), width=2)
    draw.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=(20, 26, 38), outline=(60, 75, 95), width=2)

    # Impeller curved vanes
    for i in range(6):
        angle = i * (np.pi / 3.0)
        p1 = (int(cx + 45 * np.cos(angle)), int(cy + 45 * np.sin(angle)))
        p2 = (int(cx + 150 * np.cos(angle + 0.35)), int(cy + 150 * np.sin(angle + 0.35)))
        draw.line([p1, p2], fill=(100, 120, 150), width=6)

    ok_path = os.path.join(out_dir, "impeller_conforme_ok.png")
    img_ok.save(ok_path)

    # 2. Impeller with Crack Defect (Defectuoso)
    img_defect = img_ok.copy()
    draw_def = ImageDraw.Draw(img_defect)
    crack_pts = [
        (cx + 65, cy - 65),
        (cx + 80, cy - 45),
        (cx + 100, cy - 52),
        (cx + 120, cy - 30)
    ]
    draw_def.line(crack_pts, fill=(10, 10, 15), width=4)
    draw_def.line(crack_pts, fill=(230, 80, 80), width=1)

    defect_path = os.path.join(out_dir, "impeller_defecto_crack.png")
    img_defect.save(defect_path)
    print("Samples successfully generated:")
    print(" -", ok_path)
    print(" -", defect_path)

if __name__ == "__main__":
    create_samples()
