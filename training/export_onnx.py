"""
SmartBin AI — Exportar modelos a ONNX
======================================
Convierte los checkpoints .pth entrenados a formato ONNX
para inferencia rápida en FastAPI (CPU-optimized).

Uso:
  !python training/export_onnx.py
"""

import sys, json, shutil
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import timm
import onnx
import onnxruntime as ort
import numpy as np

IN_COLAB = "google.colab" in sys.modules
ROOT = Path("/content/smartbin-ai") if IN_COLAB else Path(__file__).resolve().parent.parent

DEVICE      = torch.device("cpu")   # Exportar siempre en CPU
IMG_SIZE    = 224
DET_SIZE    = 512
NUM_CLASSES = 3

CKPT_CLS  = ROOT / "training/checkpoints/classifier_best.pth"
CKPT_DET  = ROOT / "training/checkpoints/detector_best.pth"
ONNX_DIR  = ROOT / "training/exports"
BACKEND_MODELS = ROOT / "backend/models"

ONNX_DIR.mkdir(parents=True, exist_ok=True)
BACKEND_MODELS.mkdir(parents=True, exist_ok=True)


# ── Modelos ───────────────────────────────────────────────────────────────────

class SmartBinClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=False, num_classes=0, global_pool="avg")
        in_f = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_f),
            nn.Linear(in_f, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 128),  nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, NUM_CLASSES)
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))


class SmartBinDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b2", pretrained=False,
            features_only=True, out_indices=(2, 3, 4))
        feat_channels = self.backbone.feature_info.channels()[-3:]
        total_ch = sum(feat_channels)
        self.neck = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Sequential(
            nn.Linear(total_ch, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.GELU())
        self.cls_head = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, NUM_CLASSES))
        self.reg_head = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 4), nn.Sigmoid())
    def forward(self, x):
        feats  = self.backbone(x)[-3:]
        pooled = torch.cat([self.neck(f) for f in feats], dim=1)
        shared = self.proj(pooled)
        return self.cls_head(shared), self.reg_head(shared)


# ── Export helpers ────────────────────────────────────────────────────────────

def export_and_verify(model: nn.Module, dummy: torch.Tensor,
                      save_path: Path, input_names: list,
                      output_names: list, test_outputs=None) -> bool:
    """Exporta a ONNX y verifica con onnxruntime."""
    model.eval().to(DEVICE)

    torch.onnx.export(
        model, dummy, str(save_path),
        export_params=True, opset_version=17,
        do_constant_folding=True,
        input_names=input_names, output_names=output_names,
        dynamic_axes={n: {0: "batch"} for n in input_names + output_names}
    )

    # Verificar con onnx
    onnx_model = onnx.load(str(save_path))
    onnx.checker.check_model(onnx_model)

    # Verificar con onnxruntime
    sess = ort.InferenceSession(str(save_path),
                                providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {input_names[0]: dummy.numpy()})

    # Comparar outputs
    if test_outputs is not None:
        if isinstance(test_outputs, torch.Tensor):
            test_outputs = [test_outputs]
        for i, (ort_o, pt_o) in enumerate(zip(ort_out, test_outputs)):
            diff = np.abs(ort_o - pt_o.detach().numpy()).max()
            print(f"    Output[{i}] max diff PyTorch vs ONNX: {diff:.6f}")
            if diff > 1e-3:
                print(f"    ⚠️  Diferencia alta en output[{i}] — revisar exportación")

    size_mb = save_path.stat().st_size / 1024 / 1024
    print(f"    ✅ Verificado: {save_path.name} ({size_mb:.1f} MB)")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SmartBin AI — Exportación de Modelos a ONNX")
    print("=" * 60)

    results = {}

    # ── Clasificador ──────────────────────────────────────────
    print("\n  [1/2] Exportando Clasificador (EfficientNet-B4)...")
    cls_model = SmartBinClassifier()
    if CKPT_CLS.exists():
        ckpt = torch.load(str(CKPT_CLS), map_location="cpu")
        cls_model.load_state_dict(ckpt["model_state"])
        print(f"    Checkpoint: epoch={ckpt['epoch']} val_acc={ckpt['val_acc']:.4f}")
    else:
        print(f"    ⚠️  Sin checkpoint, exportando pesos random (solo para prueba de estructura)")

    dummy_cls = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        pt_out_cls = cls_model(dummy_cls)

    onnx_cls = ONNX_DIR / "classifier.onnx"
    ok = export_and_verify(cls_model, dummy_cls, onnx_cls,
                           ["input"], ["logits"], pt_out_cls)
    if ok:
        shutil.copy2(onnx_cls, BACKEND_MODELS / "classifier.onnx")
        results["classifier"] = {"path": str(onnx_cls), "ok": True}

    # ── Detector ──────────────────────────────────────────────
    print("\n  [2/2] Exportando Detector (EfficientDet-D2)...")
    det_model = SmartBinDetector()
    if CKPT_DET.exists():
        ckpt = torch.load(str(CKPT_DET), map_location="cpu")
        det_model.load_state_dict(ckpt["model_state"])
        print(f"    Checkpoint: epoch={ckpt['epoch']} val_acc={ckpt['val_acc']:.4f}")
    else:
        print(f"    ⚠️  Sin checkpoint, exportando estructura")

    dummy_det = torch.randn(1, 3, DET_SIZE, DET_SIZE)
    with torch.no_grad():
        pt_cls, pt_bbox = det_model(dummy_det)

    onnx_det = ONNX_DIR / "detector.onnx"
    ok = export_and_verify(det_model, dummy_det, onnx_det,
                           ["input"], ["cls_logits", "bbox_pred"],
                           [pt_cls, pt_bbox])
    if ok:
        shutil.copy2(onnx_det, BACKEND_MODELS / "detector.onnx")
        results["detector"] = {"path": str(onnx_det), "ok": True}

    # ── Resumen ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  ✅ EXPORTACIÓN COMPLETADA")
    for name, info in results.items():
        size = Path(info["path"]).stat().st_size / 1024 / 1024
        print(f"  • {name:<15}: {Path(info['path']).name} ({size:.1f} MB)")
    print(f"\n  Modelos en: {BACKEND_MODELS}/")
    print(f"  ➡️  Siguiente: python backend/main.py")
    print(f"{'='*60}")

    with open(ONNX_DIR / "export_report.json", "w") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "exports": results}, f, indent=2)


if __name__ == "__main__":
    main()
