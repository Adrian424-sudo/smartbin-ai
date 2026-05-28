# 🗑️ SmartBin AI
## Contenedor Inteligente de Clasificación de Residuos Escolares

Sistema de visión computacional con IA para clasificar residuos en tiempo real mediante webcam.
Combina **clasificación**, **detección con localización** e **instancia de segmentación**,
todo ejecutado de forma local (sin nube, CPU-friendly).

---

## 🏗️ Arquitectura del Sistema

```
Webcam / Imagen
      ↓
OpenCV Preprocesamiento
      ↓
┌─────────────────────────────────────────────┐
│           Pipeline de Inferencia            │
│  1. EfficientNet-B4  → Clasificación        │
│  2. EfficientDet-D2  → Detection + BBox     │
│  3. SAM2 Tiny        → Instance Segmentation│
└─────────────────────────────────────────────┘
      ↓
FastAPI (puerto 8000)
      ↓
React Frontend (puerto 5173)
      ↓
┌─────────────────────────────────────────────┐
│  • Clase predicha (≥85% confianza)          │
│  • Bounding box superpuesto                 │
│  • Máscara de segmentación                  │
│  • Recomendación de contenedor + color      │
└─────────────────────────────────────────────┘
```

---

## 📦 Stack Tecnológico

| Componente | Tecnología |
|---|---|
| Clasificación | EfficientNet-B4 (timm) |
| Detección | EfficientDet-D2 (effdet) |
| Segmentación | SAM2 Hiera Tiny (Meta) |
| Exportación | ONNX Runtime |
| Augmentación | Albumentations |
| Backend | FastAPI + WebSocket |
| Frontend | React + Vite + TailwindCSS |
| Métricas | scikit-learn |

---

## 🗂️ Categorías de Residuos

| Categoría | Contenedor | Ejemplos |
|---|---|---|
| 🟢 Orgánico | Verde | Restos de comida, cáscaras, servilletas sucias |
| 🟡 Reciclable | Amarillo | Botellas PET, latas, papel limpio, cartón |
| ⚫ No Reciclable | Negro | Unicel, popotes, envoltorios sucios, papel encerado |

---

## 🚀 Instalación Rápida

```bash
# 1. Clonar/descargar el proyecto
cd smartbin-ai

# 2. Ejecutar el setup automático
bash scripts/setup.sh

# 3. Activar entorno virtual
source venv/bin/activate
```

---

## 📋 Flujo de Trabajo

### Fase 1 — Dataset Pipeline
```bash
# 1a. Coloca tus imágenes en:
#     dataset/raw/organico/
#     dataset/raw/reciclable/
#     dataset/raw/no_reciclable/

# 1b. Organizar y validar
python labeling/01_organize_dataset.py

# 1c. Split train/val/test (70/15/15)
python labeling/02_split_dataset.py

# 1d. Augmentación (~2000 imgs/clase)
python labeling/03_augment_dataset.py

# 1e. Estadísticas finales
python labeling/04_dataset_stats.py
```

### Fase 2 — Entrenamiento
```bash
# Clasificador (EfficientNet-B4)
python training/train_classifier.py

# Detector (EfficientDet-D2)
python training/train_detector.py

# Segmentador (SAM2)
python training/train_segmentor.py

# Evaluar y generar métricas
python training/evaluate.py
```

### Fase 3 — Exportar a ONNX
```bash
python training/export_onnx.py
```

### Fase 4 — Levantar el Sistema
```bash
# Terminal 1: Backend API
cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Frontend
cd frontend && npm run dev
```

Acceder en: **http://localhost:5173**

---

## 📊 Métricas Reportadas

- Accuracy, Precision, Recall, F1-Score (por clase y macro)
- Matriz de confusión
- Curvas de entrenamiento (loss, accuracy)
- Análisis de falsos positivos / falsos negativos
- Confianza mínima: **85%**

---

## 📁 Estructura del Proyecto

```
smartbin-ai/
├── config/
│   └── config.yaml              # Configuración central
├── dataset/
│   ├── raw/                     # Tus imágenes originales
│   ├── processed/               # Split train/val/test
│   ├── augmented/               # Imágenes augmentadas
│   └── stats/                   # Reportes y gráficas
├── labeling/
│   ├── 01_organize_dataset.py
│   ├── 02_split_dataset.py
│   ├── 03_augment_dataset.py
│   └── 04_dataset_stats.py
├── training/
│   ├── train_classifier.py
│   ├── train_detector.py
│   ├── train_segmentor.py
│   ├── evaluate.py
│   ├── confusion_matrix.py
│   └── export_onnx.py
├── backend/
│   ├── main.py
│   ├── inference/
│   ├── routers/
│   └── utils/
├── frontend/
│   └── src/
├── scripts/
│   └── setup.sh
└── requirements.txt
```

---

## ⚙️ Configuración

Edita `config/config.yaml` para ajustar:
- Número de épocas
- Batch size
- Umbral de confianza (por defecto: 85%)
- Índice de webcam
- Objetivo de augmentación por clase

---

## 📝 Notas

- **CPU Only**: El sistema está optimizado para CPU. El entrenamiento tardará más
  pero producirá resultados de calidad con los hiperparámetros configurados.
- **SAM2**: Se usa la versión `hiera_tiny` para minimizar uso de memoria en CPU.
- **ONNX**: Los modelos se exportan a ONNX para inferencia más rápida en producción.
- **Umbral 85%**: El sistema solo reporta predicciones con ≥85% de confianza.
