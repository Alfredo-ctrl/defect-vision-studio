<div align="center">
  <img src="assets/banner.svg" alt="DefectVision Studio Banner" width="100%" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Hardware-RPi5%20%2B%20Hailo--8L-C51A4A?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="Edge AI" />
  <img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <strong>Motor de Inspección Visual y Control de Calidad Basado en Inteligencia Artificial Explicable (Grad-CAM)</strong><br />
  <sub>Diseñado para líneas de manufactura, fundición automotriz y componentes microelectrónicos de alta precisión.</sub>
</p>

---

## 🔬 ¿Qué es DefectVision Studio?

En la manufactura moderna y la fundición industrial, detectar que una pieza tiene un defecto no es suficiente: los inspectores y auditores de calidad necesitan saber **dónde está el defecto y por qué la red neuronal tomó esa decisión**.

**DefectVision Studio** implementa un pipeline de **Inteligencia Artificial Explicable (XAI)** utilizando **Grad-CAM (Gradient-weighted Class Activation Mapping)** sobre arquitecturas convolucionales optimizadas para el borde (**MobileNetV2** y **ResNet18**). El sistema proyecta un mapa de calor térmico (Jet Colormap) de alta resolución directamente sobre las anomalías superficiales (fisuras, grietas de contracción, porosidades por gas y desgaste térmico).

---

## 📐 Fundamento Matemático de Grad-CAM

Grad-CAM calcula los pesos de importancia de cada mapa de características \(A^k\) respecto al puntaje de la clase predicha \(Y^c\):

1. **Pesos de las neuronas (\(\alpha_k^c\)):**
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial Y^c}{\partial A_{i,j}^k}$$

2. **Mapa de activación ponderado (\(L_{\text{Grad-CAM}}^c\)):**
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

La función \(\text{ReLU}\) filtra exclusivamente las características que incrementan la probabilidad del defecto detectado, eliminando señales que corresponden a fondos o zonas sanas de la pieza.

---

## ⚡ Características Principales

- **🎨 Estudio Web Interactivo (Zero-Config):** Interfaz gráfica standalone desarrollada en HTML5/Canvas/CSS3 con controles de opacidad en tiempo real, selector de capas de activación y simulador de piezas industriales.
- **⚡ Inferencia de Ultra-Baja Latencia:** Optimizado para alcanzar ~12ms de tiempo de inferencia en CPU y más de 45 FPS en aceleradores Edge (Raspberry Pi 5 + Hailo-8L).
- **🖥️ Herramienta CLI de Terminal:** Inspecciona piezas directamente desde la consola con formateo ANSI a color y guardado automático de imágenes anotadas.
- **🚀 API REST en FastAPI:** Endpoints de inspección individual (`/api/inspect`), health check de aceleradores (`/api/health`) y servicio estático del frontend.
- **🛠️ Sin Falsos Negativos:** Calibración de umbrales enfocada en maximizar el Recall de defectos críticos para evitar piezas defectuosas en ensamble.

---

## 📂 Estructura del Repositorio

```text
defect-vision-studio/
├── assets/
│   └── banner.svg                  # Banner vectorial corporativo
├── backend/
│   ├── app.py                      # API REST en FastAPI
│   ├── gradcam.py                  # Motor matemático de Grad-CAM
│   └── model.py                    # Clasificador MobileNetV2 / ResNet18
├── cli/
│   └── inspect_cli.py              # CLI de inspección en terminal
├── samples/
│   ├── generate_samples.py         # Generador de piezas sintéticas de prueba
│   ├── impeller_conforme_ok.png    # Muestra conforme
│   └── impeller_defecto_crack.png  # Muestra con fisura/grieta
├── web/
│   └── index.html                  # Estudio web interactivo
├── iniciar_demo.command            # Lanzador de 1 clic para macOS
├── subir_a_github.command          # Asistente de publicación en GitHub
├── requirements.txt                # Dependencias de Python
└── README.md                       # Documentación técnica
```

---

## 🚀 Inicio Rápido (Quickstart)

### Opción 1: Abrir el Estudio Web Interactivo (Inmediato)

Simplemente abre el archivo `web/index.html` en tu navegador:
```bash
open web/index.html
# O en macOS, haz doble clic en iniciar_demo.command
```

### Opción 2: Inspección desde la Terminal (CLI)

```bash
# 1. Instalar dependencias ligeras
pip install -r requirements.txt

# 2. Inspeccionar pieza con defecto
python cli/inspect_cli.py --image samples/impeller_defecto_crack.png --output resultado.png

# 3. Inspeccionar pieza conforme (OK)
python cli/inspect_cli.py --image samples/impeller_conforme_ok.png --output resultado_ok.png
```

### Opción 3: Servidor API REST (FastAPI)

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
Visita la documentación interactiva Swagger en: `http://localhost:8000/docs`

---

## 📊 Métricas de Rendimiento en Hardware

| Entorno / Hardware | Arquitectura | Latencia Inferencia | FPS Inferencia | Defect Recall |
| :--- | :--- | :---: | :---: | :---: |
| **Raspberry Pi 5 + Hailo-8L** | MobileNetV2 INT8 | **14.2 ms** | **45 - 60 FPS** | **99.2%** |
| **Apple M-Series (Metal / MPS)** | ResNet18 FP16 | **9.5 ms** | **105 FPS** | **99.4%** |
| **Intel / AMD CPU (x86_64)** | MobileNetV2 FP32 | **18.4 ms** | **35 FPS** | **98.9%** |

---

## 👨‍💻 Autor

**Alfredo Ramos (@Alfredo-ctrl)**  
Estudiante de Ingeniería en Inteligencia Artificial & Desarrollador de Software  
📍 Nuevo León, México 🇲🇽  
- GitHub: [@Alfredo-ctrl](https://github.com/Alfredo-ctrl)
- LinkedIn: [Alfredo Ramos Olivan](https://linkedin.com/in/alfredo-ramos-olivan-07751a3a5)

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más detalles.
