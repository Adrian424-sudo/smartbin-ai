"""
SmartBin AI — FastAPI Backend Principal
========================================
Expone los endpoints:
  POST /api/classify        → clasificación de imagen subida
  POST /api/detect          → detección + bbox
  POST /api/pipeline        → pipeline completo
  GET  /api/status          → estado de modelos
  WS   /ws/stream           → stream webcam en tiempo real
  GET  /api/metrics         → métricas del modelo entrenado

Uso:
  uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

import sys, io, json, base64, asyncio, time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.inference.engine import (
    classify, detect, full_pipeline, draw_results, models_status, CONF_THRESH
)

# ══════════════════════════════════════════════════════════════════════════════
#  APP
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="SmartBin AI API",
    description="Sistema de clasificación de residuos escolares con IA",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Webcam global ─────────────────────────────────────────────────────────────
_webcam: Optional[cv2.VideoCapture] = None
_webcam_index = 0


def get_webcam() -> cv2.VideoCapture:
    global _webcam
    if _webcam is None or not _webcam.isOpened():
        _webcam = cv2.VideoCapture(_webcam_index)
        _webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        _webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        _webcam.set(cv2.CAP_PROP_FPS, 30)
    return _webcam


def frame_to_base64(frame_bgr: np.ndarray, quality: int = 80) -> str:
    """Convierte frame BGR a JPEG base64 para enviar por WebSocket."""
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def upload_to_bgr(file_bytes: bytes) -> np.ndarray:
    """Convierte bytes de archivo subido a imagen BGR."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
    return img


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS REST
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return {
        "app": "SmartBin AI",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "/api/status",
    }


@app.get("/api/status")
async def status():
    """Estado de los modelos y configuración."""
    return {
        "ok": True,
        "models": models_status(),
        "conf_threshold": CONF_THRESH,
        "categories": ["organico", "reciclable", "no_reciclable"],
    }


@app.post("/api/classify")
async def api_classify(file: UploadFile = File(...)):
    """
    Clasifica una imagen subida.
    Acepta: jpg, jpeg, png, webp, bmp
    Retorna: clase, confianza, recomendación de contenedor
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    t0   = time.perf_counter()
    data = await file.read()
    img  = upload_to_bgr(data)
    result = classify(img)
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["image_size"]   = {"width": img.shape[1], "height": img.shape[0]}
    return JSONResponse(result)


@app.post("/api/detect")
async def api_detect(file: UploadFile = File(...)):
    """
    Detección + localización: clase + bounding box.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    t0   = time.perf_counter()
    data = await file.read()
    img  = upload_to_bgr(data)
    result = detect(img)
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["image_size"]   = {"width": img.shape[1], "height": img.shape[0]}
    return JSONResponse(result)


@app.post("/api/pipeline")
async def api_pipeline(file: UploadFile = File(...)):
    """
    Pipeline completo: clasificación + detección + segmentación.
    También retorna la imagen anotada en base64.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    t0   = time.perf_counter()
    data = await file.read()
    img  = upload_to_bgr(data)

    result = full_pipeline(img)
    annotated = draw_results(img, result)

    result["inference_ms"]     = round((time.perf_counter() - t0) * 1000, 2)
    result["image_size"]       = {"width": img.shape[1], "height": img.shape[0]}
    result["annotated_base64"] = frame_to_base64(annotated, quality=85)
    return JSONResponse(result)


@app.post("/api/webcam/capture")
async def webcam_capture():
    """
    Captura un frame de la webcam y lo procesa con el pipeline completo.
    """
    cam = get_webcam()
    ok, frame = cam.read()
    if not ok or frame is None:
        raise HTTPException(500, "No se pudo capturar frame de la webcam")

    t0     = time.perf_counter()
    result = full_pipeline(frame)
    annotated = draw_results(frame, result)

    result["inference_ms"]     = round((time.perf_counter() - t0) * 1000, 2)
    result["frame_base64"]     = frame_to_base64(frame, quality=80)
    result["annotated_base64"] = frame_to_base64(annotated, quality=80)
    return JSONResponse(result)


@app.get("/api/metrics")
async def api_metrics():
    """Retorna las métricas del modelo entrenado (del JSON generado por evaluate.py)."""
    metrics_path = ROOT / "training" / "results" / "evaluation" / "final_metrics.json"
    cls_path     = ROOT / "training" / "results" / "classifier" / "metrics.json"

    for p in [metrics_path, cls_path]:
        if p.exists():
            with open(p) as f:
                return JSONResponse(json.load(f))

    raise HTTPException(404, "Métricas no encontradas. Ejecuta training/evaluate.py primero.")


# ══════════════════════════════════════════════════════════════════════════════
#  WEBSOCKET — STREAM EN TIEMPO REAL
# ══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    Stream de webcam en tiempo real con inferencia.

    El cliente envía mensajes JSON:
      {"action": "start"}   → inicia el stream
      {"action": "stop"}    → detiene el stream
      {"action": "capture"} → captura y clasifica un frame

    El servidor envía mensajes JSON:
      {"type": "frame", "base64": "...", "result": {...}}
      {"type": "error", "message": "..."}
      {"type": "status", "message": "..."}
    """
    await websocket.accept()
    streaming  = False
    cam        = None
    frame_skip = 0   # Procesa inferencia cada N frames para reducir latencia

    try:
        await websocket.send_json({"type": "status", "message": "Conectado a SmartBin AI"})

        while True:
            # Recibir mensaje del cliente con timeout
            try:
                msg = await asyncio.wait_for(websocket.receive_json(), timeout=0.05)
                action = msg.get("action", "")

                if action == "start":
                    cam = get_webcam()
                    streaming = True
                    await websocket.send_json({"type": "status", "message": "Stream iniciado"})

                elif action == "stop":
                    streaming = False
                    await websocket.send_json({"type": "status", "message": "Stream detenido"})

                elif action == "capture":
                    if cam is None:
                        cam = get_webcam()
                    ok, frame = cam.read()
                    if ok:
                        result    = full_pipeline(frame)
                        annotated = draw_results(frame, result)
                        result.pop("segmentation_mask_shape", None)
                        await websocket.send_json({
                            "type":     "capture",
                            "base64":   frame_to_base64(annotated),
                            "result":   result,
                        })

                elif action == "set_skip":
                    frame_skip = int(msg.get("value", 2))

            except asyncio.TimeoutError:
                pass   # Sin mensaje, continuar con el stream
            except Exception:
                pass

            # Stream continuo
            if streaming and cam is not None:
                ok, frame = cam.read()
                if not ok:
                    await websocket.send_json({"type": "error", "message": "Error leyendo webcam"})
                    streaming = False
                    continue

                # Inferencia cada frame_skip+1 frames
                if frame_skip == 0 or (frame_skip > 0 and
                   getattr(websocket_stream, "_fcount", 0) % (frame_skip + 1) == 0):
                    result    = full_pipeline(frame)
                    annotated = draw_results(frame, result)
                    result.pop("segmentation_mask_shape", None)
                    await websocket.send_json({
                        "type":   "frame",
                        "base64": frame_to_base64(annotated, quality=70),
                        "result": result,
                    })
                else:
                    # Frame sin inferencia (más rápido)
                    await websocket.send_json({
                        "type":   "frame",
                        "base64": frame_to_base64(frame, quality=70),
                        "result": None,
                    })

                websocket_stream._fcount = getattr(websocket_stream, "_fcount", 0) + 1
                await asyncio.sleep(1 / 15)   # ~15 FPS

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except:
            pass


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=1,
        log_level="info",
    )
