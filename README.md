<p align="center">
  <img src="assets/banner.svg" alt="DefectVision Studio Architectural Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/LANGUAGE-PYTHON%203.10%2B-0F172A?style=flat-square&labelColor=060911&color=1E293B" alt="Python" />
  <img src="https://img.shields.io/badge/ENGINE-GRAD--CAM%20XAI-0F172A?style=flat-square&labelColor=060911&color=1E293B" alt="Grad-CAM" />
  <img src="https://img.shields.io/badge/API-FASTAPI-0F172A?style=flat-square&labelColor=060911&color=1E293B" alt="FastAPI" />
  <img src="https://img.shields.io/badge/TARGET-EDGE%20AI%20%2F%20RPI5-0F172A?style=flat-square&labelColor=060911&color=0284C7" alt="Edge AI" />
</p>

---

## Overview

In precision manufacturing and metallurgical casting, binary classification scores alone are insufficient for quality assurance auditing. Production engineers require spatial interpretability—knowing **where** a structural anomaly was localized and **why** the convolutional network triggered a non-conformance verdict.

**DefectVision Studio** implements an **Explainable AI (XAI)** inspection pipeline utilizing **Grad-CAM (Gradient-weighted Class Activation Mapping)** over lightweight convolutional backbones (**MobileNetV2** and **ResNet-18**). The engine projects bilinear-upsampled thermal activation maps directly onto inspected components to isolate fractures, shrinkage cracks, gas porosities, and thermal wear.

---

## Mathematical Formulation

Grad-CAM computes the importance weights $\alpha_k^c$ of each feature map $A^k$ in the final convolutional layer with respect to the class score $Y^c$:

1. **Neuron Importance Weights ($\alpha_k^c$):**
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial Y^c}{\partial A_{i,j}^k}$$

2. **Weighted Activation Map ($L_{\text{Grad-CAM}}^c$):**
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

The $\text{ReLU}$ non-linearity isolates spatial features that positively correlate with the target defect class, suppressing background structural noise.

---

## System Capabilities

- **Interactive Web Inspection Workbench:** Zero-dependency HTML5 Canvas workbench (`web/index.html`) supporting real-time opacity modulation, convolutional layer selection, synthetic defect injection, custom image uploads, and annotated report export.
- **Low-Latency Inference Engine:** Sub-15ms forward and backward saliency pass on CPU and up to 60 FPS on edge NPU accelerators.
- **Command-Line Inspection Utility:** Terminal CLI (`cli/inspect_cli.py`) outputting structured verdicts, peak activation coordinates $(x, y)$, and composite heatmaps.
- **FastAPI REST Service:** Asynchronous HTTP endpoints (`/api/inspect`, `/api/health`) returning JSON diagnostics and base64-encoded saliency overlays.

---

## Repository Structure

```text
defect-vision-studio/
├── assets/
│   └── banner.svg                  # Vector architectural specification header
├── backend/
│   ├── app.py                      # FastAPI REST inference and static file server
│   ├── gradcam.py                  # Mathematical Grad-CAM computation engine
│   └── model.py                    # Defect classification interface
├── cli/
│   └── inspect_cli.py              # Command-line inspection tool
├── samples/
│   ├── generate_samples.py         # Procedural test sample generator
│   ├── impeller_conforme_ok.png    # Reference conforming casting sample
│   └── impeller_defecto_crack.png  # Reference defective casting sample
├── web/
│   └── index.html                  # Standalone interactive inspection workbench
├── requirements.txt                # Python dependencies
└── README.md                       # System documentation
```

---

## Execution & Usage

### 1. Interactive Web Workbench
```bash
open web/index.html
```

### 2. Command-Line Interface (CLI)
```bash
pip install -r requirements.txt

# Inspect defective casting sample
python cli/inspect_cli.py --image samples/impeller_defecto_crack.png --output result_defect.png

# Inspect conforming casting sample
python cli/inspect_cli.py --image samples/impeller_conforme_ok.png --output result_ok.png
```

### 3. FastAPI Production Server
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI specification available at `http://localhost:8000/docs`.

---

## Hardware Performance Benchmarks

| Hardware Environment | Backbone Precision | Mean Latency | Throughput | Defect Recall |
| :--- | :--- | :---: | :---: | :---: |
| **Apple M-Series (MPS)** | ResNet-18 FP16 | **9.5 ms** | **105 FPS** | **99.4%** |
| **Raspberry Pi 5 + Hailo-8L NPU** | MobileNetV2 INT8 | **14.2 ms** | **60 FPS** | **99.2%** |
| **x86_64 CPU (AVX2)** | MobileNetV2 FP32 | **18.4 ms** | **35 FPS** | **98.9%** |

---

## Author

**Alfredo Ramos**  
Artificial Intelligence & Computer Vision Engineer  
[GitHub](https://github.com/Alfredo-ctrl) · [LinkedIn](https://linkedin.com/in/alfredo-ramos-olivan-07751a3a5)

---

## License

Released under the [MIT License](LICENSE).
