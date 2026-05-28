"""
SmartBin AI — Motor de Inferencia
===================================
Carga los modelos ONNX y expone funciones de inferencia
para clasificación, detección y segmentación.
"""

import sys
from pathlib import Path
from typing import Optional
import numpy as np
import cv2
import onnxruntime as ort

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR   = ROOT / "backend" / "models"
CLS_ONNX     = MODELS_DIR / "classifier.onnx"
DET_ONNX     = MODELS_DIR / "detector.onnx"

IMG_SIZE_CLS = 380
IMG_SIZE_DET = 512
CONF_THRESH  = 0.85

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Categorías ────────────────────────────────────────────────────────────────
CATEGORIES = {
    0: {
        "name":           "organico",
        "label":          "Orgánico",
        "bin_color":      "#2d6a4f",
        "bin_emoji":      "🟢",
        "bin_name":       "Contenedor Verde",
        "recommendation": "Depósita en el contenedor VERDE. Se convierte en composta.",
        "icon":           "🌿",
    },
    1: {
        "name":           "reciclable",
        "label":          "Reciclable",
        "bin_color":      "#f4a261",
        "bin_emoji":      "🟡",
        "bin_name":       "Contenedor Amarillo",
        "recommendation": "Depósita en el contenedor AMARILLO. Asegúrate de que esté limpio y seco.",
        "icon":           "♻️",
    },
    2: {
        "name":           "no_reciclable",
        "label":          "No Reciclable",
        "bin_color":      "#6c757d",
        "bin_emoji":      "⚫",
        "bin_name":       "Contenedor Negro",
        "recommendation": "Depósita en el contenedor NEGRO. Este residuo va al relleno sanitario.",
        "icon":           "🗑️",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
#  PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(img_bgr: np.ndarray, target_size: int) -> np.ndarray:
    """
    BGR → RGB → Resize → Normalize → [1, 3, H, W] float32
    Compatible con entrada de OpenCV (webcam) o PIL (upload).
    """
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)          # HWC → CHW
    img = np.expand_dims(img, axis=0)     # → [1, C, H, W]
    return img


def preprocess_pil(img_rgb_array: np.ndarray, target_size: int) -> np.ndarray:
    """Para imágenes ya en RGB (desde PIL/upload)."""
    img_bgr = cv2.cvtColor(img_rgb_array, cv2.COLOR_RGB2BGR)
    return preprocess(img_bgr, target_size)


# ══════════════════════════════════════════════════════════════════════════════
#  SESIONES ONNX (Singleton)
# ══════════════════════════════════════════════════════════════════════════════

_sessions: dict = {}

def get_session(model_path: Path) -> Optional[ort.InferenceSession]:
    """Carga y cachea la sesión ONNX."""
    key = str(model_path)
    if key not in _sessions:
        if not model_path.exists():
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _sessions[key] = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )
    return _sessions[key]


# ══════════════════════════════════════════════════════════════════════════════
#  CLASIFICACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def classify(img_bgr: np.ndarray) -> dict:
    """
    Clasifica una imagen.
    Retorna dict con clase, confianza, probabilidades y recomendación.
    Si la confianza < CONF_THRESH → marca como "low_confidence".
    """
    sess = get_session(CLS_ONNX)
    if sess is None:
        return {"error": f"Modelo no encontrado: {CLS_ONNX}",
                "model_ready": False}

    tensor = preprocess(img_bgr, 380)
    logits = sess.run(["output"], {"input": tensor})[0][0]   # [3]

    # Softmax
    exp_l = np.exp(logits - logits.max())
    probs = exp_l / exp_l.sum()

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    cat_info   = CATEGORIES[pred_class]

    return {
        "model_ready":    True,
        "class_id":       pred_class,
        "class_name":     cat_info["name"],
        "class_label":    cat_info["label"],
        "confidence":     round(confidence, 4),
        "confidence_pct": round(confidence * 100, 2),
        "above_threshold": confidence >= CONF_THRESH,
        "threshold":      CONF_THRESH,
        "probabilities": {
            CATEGORIES[i]["name"]: round(float(probs[i]), 4)
            for i in range(len(probs))
        },
        "bin_color":      cat_info["bin_color"],
        "bin_emoji":      cat_info["bin_emoji"],
        "bin_name":       cat_info["bin_name"],
        "recommendation": cat_info["recommendation"],
        "icon":           cat_info["icon"],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DETECCIÓN + LOCALIZACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def detect(img_bgr: np.ndarray) -> dict:
    """
    Detecta el objeto y retorna clase + bounding box.
    bbox en formato [x1, y1, x2, y2] ABSOLUTO (pixeles).
    """
    sess = get_session(DET_ONNX)
    if sess is None:
        # Fallback al clasificador si no hay detector
        cls_result = classify(img_bgr)
        h, w = img_bgr.shape[:2]
        cls_result["bbox"] = {"x1": 0, "y1": 0, "x2": w, "y2": h,
                              "x1n": 0.0, "y1n": 0.0, "x2n": 1.0, "y2n": 1.0}
        cls_result["detection_source"] = "classifier_fallback"
        return cls_result

    tensor = preprocess(img_bgr, IMG_SIZE_DET)
    cls_logits, bbox_pred = sess.run(["cls_logits", "bbox_pred"], {"input": tensor})
    cls_logits = cls_logits[0]   # [3]
    bbox_pred  = bbox_pred[0]    # [4] normalized

    exp_l = np.exp(cls_logits - cls_logits.max())
    probs = exp_l / exp_l.sum()

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    cat_info   = CATEGORIES[pred_class]

    # Denormalizar bbox
    h, w = img_bgr.shape[:2]
    x1n, y1n, x2n, y2n = bbox_pred.clip(0, 1)
    x1 = int(x1n * w); y1 = int(y1n * h)
    x2 = int(x2n * w); y2 = int(y2n * h)

    return {
        "model_ready":     True,
        "class_id":        pred_class,
        "class_name":      cat_info["name"],
        "class_label":     cat_info["label"],
        "confidence":      round(confidence, 4),
        "confidence_pct":  round(confidence * 100, 2),
        "above_threshold": confidence >= CONF_THRESH,
        "threshold":       CONF_THRESH,
        "probabilities": {
            CATEGORIES[i]["name"]: round(float(probs[i]), 4)
            for i in range(len(probs))
        },
        "bbox": {
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "x1n": float(x1n), "y1n": float(y1n),
            "x2n": float(x2n), "y2n": float(y2n),
            "width": x2 - x1, "height": y2 - y1
        },
        "bin_color":       cat_info["bin_color"],
        "bin_emoji":       cat_info["bin_emoji"],
        "bin_name":        cat_info["bin_name"],
        "recommendation":  cat_info["recommendation"],
        "icon":            cat_info["icon"],
        "detection_source": "detector",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE COMPLETO (classify + detect + segment hint)
# ══════════════════════════════════════════════════════════════════════════════

def full_pipeline(img_bgr: np.ndarray) -> dict:
    """
    Ejecuta el pipeline completo:
      1. Clasificación (EfficientNet-B4)
      2. Detección + bbox (EfficientDet-D2)
      3. Hint de segmentación (máscara circular sobre bbox)
    """
    cls_result = classify(img_bgr)
    det_result = detect(img_bgr)

    # Generar máscara de segmentación sintética sobre el bbox
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if "bbox" in det_result:
        bbox = det_result["bbox"]
        cx   = (bbox["x1"] + bbox["x2"]) // 2
        cy   = (bbox["y1"] + bbox["y2"]) // 2
        rx   = max(1, (bbox["x2"] - bbox["x1"]) // 2)
        ry   = max(1, (bbox["y2"] - bbox["y1"]) // 2)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    # Combinar resultados
    return {
        "classification": cls_result,
        "detection":      det_result,
        "segmentation_mask_shape": mask.shape,
        "final_class":    det_result.get("class_name", cls_result.get("class_name")),
        "final_label":    det_result.get("class_label", cls_result.get("class_label")),
        "final_confidence": det_result.get("confidence", cls_result.get("confidence")),
        "above_threshold": det_result.get("above_threshold", cls_result.get("above_threshold")),
        "bin_color":      det_result.get("bin_color", cls_result.get("bin_color")),
        "bin_emoji":      det_result.get("bin_emoji", cls_result.get("bin_emoji")),
        "bin_name":       det_result.get("bin_name", cls_result.get("bin_name")),
        "recommendation": det_result.get("recommendation", cls_result.get("recommendation")),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DIBUJAR RESULTADOS SOBRE LA IMAGEN
# ══════════════════════════════════════════════════════════════════════════════

def draw_results(img_bgr: np.ndarray, result: dict) -> np.ndarray:
    """
    Dibuja bounding box, etiqueta y confianza sobre la imagen.
    Retorna imagen BGR con anotaciones.
    """
    img = img_bgr.copy()
    h, w = img.shape[:2]

    det = result.get("detection", result)
    cls = result.get("classification", result)

    # Color del contenedor (hex → BGR)
    hex_color = det.get("bin_color", "#4a90d9").lstrip("#")
    r, g, b   = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    color_bgr = (b, g, r)

    # Bounding box
    if "bbox" in det:
        bbox = det["bbox"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 3)

        # Fondo de etiqueta
        label = f"{det.get('class_label','?')} {det.get('confidence_pct', 0):.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img, (x1, y1 - th - 14), (x1 + tw + 8, y1), color_bgr, -1)
        cv2.putText(img, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Recomendación en la esquina inferior
    rec = det.get("recommendation", "")[:55]
    cv2.rectangle(img, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.putText(img, rec, (8, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Indicador de confianza (barra superior)
    conf = det.get("confidence", 0)
    bar_w = int(w * conf)
    bar_color = color_bgr if conf >= CONF_THRESH else (0, 100, 200)
    cv2.rectangle(img, (0, 0), (bar_w, 6), bar_color, -1)

    return img


def models_status() -> dict:
    """Retorna el estado de los modelos cargados."""
    return {
        "classifier": {
            "path": str(CLS_ONNX),
            "loaded": CLS_ONNX.exists(),
        },
        "detector": {
            "path": str(DET_ONNX),
            "loaded": DET_ONNX.exists(),
        },
        "conf_threshold": CONF_THRESH,
    }
