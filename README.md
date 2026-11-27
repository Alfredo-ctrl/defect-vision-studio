# DefectVision Studio

Clasifica piezas como OK o defectuosa y muestra dónde con un heatmap.

**Prototipo honesto:** el clasificador es una heurística de luminancia y varianza — no hay modelo entrenado, no hay Grad-CAM y no hay benchmarks. La UI web, el CLI y la API son trabajo real; el modelo real es el siguiente paso.

## Qué hace y qué no hace

Hace:

- Clasifica una imagen como `ok_conforme` o `def_defectuoso` con una heurística simple (zonas muy oscuras o varianza alta de luminancia).
- Dibuja un heatmap sobre la zona que marcó la heurística.
- Expone el resultado por API REST (`/api/inspect`), por CLI y en una UI web con canvas, drag-and-drop, slider de opacidad y exportación de la imagen.

No hace (todavía):

- No hay red neuronal: nada de MobileNetV2, ResNet ni ONNX. El "puntaje" que devuelve es un número 0–1 de la heurística, no una probabilidad calibrada.
- El heatmap NO es Grad-CAM: es un blob gaussiano centrado en el píxel más oscuro de la imagen. No hay gradientes ni capas de activación.
- No hay cifras de latencia, precisión, recall ni FPS medidas. La latencia que devuelve la API es el tiempo real que tardó la heurística en esa imagen, nada más.

## Muestras

Las imágenes en `samples/` son placeholders generados con Pillow (`samples/generate_samples.py` dibuja un impeller con círculos y líneas), no fotos reales de piezas. Sirven para probar el CLI, la API y la web; no son un dataset.

## Estructura

```text
defect-vision-studio/
├── backend/
│   ├── app.py                      # API FastAPI y servidor de la web
│   ├── heuristic_heatmap.py        # Heatmap por heurística (no es Grad-CAM)
│   └── model.py                    # Clasificador por heurística
├── cli/
│   └── inspect_cli.py              # Inspección por terminal
├── samples/
│   ├── generate_samples.py         # Genera las imágenes de prueba con Pillow
│   ├── impeller_conforme_ok.png    # Placeholder: pieza sin defecto
│   └── impeller_defecto_crack.png  # Placeholder: pieza con grieta dibujada
├── tests/
│   └── test_heuristic.py           # Tests mínimos de la heurística y el heatmap
├── web/
│   └── index.html                  # UI de inspección (demo visual)
├── requirements.txt                # Dependencias
├── requirements-dev.txt            # Dependencias de desarrollo (pytest)
└── README.md                       # Esta documentación
```

## Uso

### 1. UI web

Abre `web/index.html` en el navegador para la demo visual. Sin API conectada, la demo es solo una simulación: los botones dibujan defectos simulados y las cifras aparecen como "—".

Para ver los valores reales de la heurística, sirve la app (abajo) y abre `http://localhost:8000`: la página llama a `/api/inspect` con la imagen del canvas y muestra su resultado.

### 2. CLI

```bash
pip install -r requirements.txt

# Inspeccionar la muestra con defecto
python cli/inspect_cli.py --image samples/impeller_defecto_crack.png --output result_defect.png

# Inspeccionar la muestra sin defecto
python cli/inspect_cli.py --image samples/impeller_conforme_ok.png --output result_ok.png
```

### 3. Servidor local

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Documentación interactiva en `http://localhost:8000/docs`. Es un servidor local de desarrollo, no un servicio de producción.

## API

- `GET /api/health` — estado del servicio. Devuelve `"backbone": "heuristic (no model loaded)"`.
- `POST /api/inspect` — recibe una imagen (`content-type: image/*`, máximo 10 MB) y devuelve veredicto (`PASS`/`FAIL`), resultado de la heurística, coordenada del punto marcado y la imagen anotada en base64.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -q
```

## Siguiente paso

Entrenar un clasificador real (por ejemplo, MobileNetV2 con fine-tuning sobre MVTec AD o el dataset de fundición) y entonces sí implementar Grad-CAM de verdad, con benchmarks medidos y un reporte de evaluación enlazado.

## Autor

**Alfredo Ramos Olivan**
[GitHub](https://github.com/Alfredo-ctrl) · [LinkedIn](https://linkedin.com/in/alfredo-ramos-olivan-07751a3a5)

## Licencia

Publicado bajo la [licencia MIT](LICENSE).
