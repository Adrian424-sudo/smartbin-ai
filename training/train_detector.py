"""
SmartBin AI — Fase 2B: Entrenamiento del Detector
==================================================
Modelo : EfficientDet-D2 (via effdet + timm)
Tarea  : Detection + Localization — bounding box por objeto
Entorno: Google Colab + GPU T4

PREREQUISITO: Debes tener anotaciones COCO o Pascal VOC de tus imágenes.
Si solo tienes la clasificación (sin bboxes), este script usa una estrategia
de "pseudo-detección" que genera boxes del tamaño de la imagen completa,
lo cual es válido para una webcam en la que el objeto ocupa la mayor parte
del frame.

Uso en Colab:
  %%writefile training/train_detector.py
  !python training/train_detector.py
"""

import os, sys, json, time, copy, warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
import timm
from PIL import Image
from sklearn.metrics import classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from tqdm import tqdm

# ── Detectar entorno ──────────────────────────────────────────────────────────
IN_COLAB = "google.colab" in sys.modules
ROOT = Path("/content/smartbin-ai") if IN_COLAB else Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config" / "config.yaml"
with open(CONFIG_PATH) if CONFIG_PATH.exists() else open(os.devnull) as f:
    CFG = yaml.safe_load(f) if CONFIG_PATH.exists() else {}

# Config con defaults
CATEGORIES   = ["organico", "reciclable", "no_reciclable"]
NUM_CLASSES  = 3
DET_SIZE     = 512     # EfficientDet-D2 input
PROC_DIR     = ROOT / "dataset" / "processed"
AUG_DIR      = ROOT / "dataset" / "augmented"
RESULT_DIR   = ROOT / "training" / "results" / "detector"
CKPT_PATH    = ROOT / "training" / "checkpoints" / "detector_best.pth"
ONNX_PATH    = ROOT / "training" / "exports" / "detector.onnx"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

# Hiperparámetros
EPOCHS     = 40
BATCH_SIZE = 8 if DEVICE.type == "cpu" else 16
LR         = 5e-5
PATIENCE   = 8
CONF_THRESH = 0.85
IOU_THRESH  = 0.5

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET CON PSEUDO-BBOXES
# ══════════════════════════════════════════════════════════════════════════════

class WasteDetectionDataset(Dataset):
    """
    Dataset para detección. Si no tienes anotaciones COCO,
    usa el full-image bbox como ground truth (estrategia válida
    para webcam de contenedor donde el objeto ocupa ~70-100% del frame).

    Si TIENES anotaciones COCO (dataset/annotations/*.json), las carga automáticamente.
    """

    CAT2ID = {"organico": 0, "reciclable": 1, "no_reciclable": 2}

    def __init__(self, img_dir: Path, split: str = "train", img_size: int = DET_SIZE):
        self.img_size = img_size
        self.split    = split
        self.samples  = []   # [(img_path, class_id, bbox_xyxy_normalized)]

        # Verificar si hay anotaciones COCO
        coco_path = ROOT / "dataset" / "annotations" / f"{split}.json"
        if coco_path.exists():
            self._load_coco(coco_path, img_dir)
        else:
            self._load_pseudo_bbox(img_dir)

        self.transforms = self._build_transforms(split)
        print(f"  [{split}] Detector dataset: {len(self.samples)} imágenes")

    def _load_pseudo_bbox(self, img_dir: Path):
        """Genera bboxes del tamaño completo de la imagen (pseudo ground truth)."""
        for cat in CATEGORIES:
            cat_dir = img_dir / cat if (img_dir / cat).exists() else img_dir
            if not cat_dir.exists():
                continue
            for img_path in cat_dir.glob("*.jpg"):
                # Bbox normalizada = imagen completa con pequeño margen
                # [x_min, y_min, x_max, y_max] normalizados [0,1]
                bbox = [0.02, 0.02, 0.98, 0.98]
                self.samples.append((img_path, self.CAT2ID[cat], bbox))

    def _load_coco(self, coco_path: Path, img_dir: Path):
        """Carga anotaciones formato COCO JSON."""
        with open(coco_path) as f:
            coco = json.load(f)

        id2file = {img["id"]: img["file_name"] for img in coco["images"]}
        id2size = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}

        for ann in coco["annotations"]:
            img_id  = ann["image_id"]
            cat_id  = ann["category_id"] - 1   # 0-indexed
            W, H    = id2size[img_id]
            x, y, w, h = ann["bbox"]   # COCO format: x,y,w,h absolutos
            bbox = [x/W, y/H, (x+w)/W, (y+h)/H]   # normalizar
            img_path = img_dir / id2file[img_id]
            self.samples.append((img_path, cat_id, bbox))

    def _build_transforms(self, split: str) -> T.Compose:
        if split == "train":
            return T.Compose([
                T.Resize((self.img_size, self.img_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ])
        return T.Compose([
            T.Resize((self.img_size, self.img_size)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_id, bbox = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img_t = self.transforms(img)
        return img_t, torch.tensor(class_id, dtype=torch.long), torch.tensor(bbox, dtype=torch.float32)


def collate_fn(batch):
    imgs    = torch.stack([b[0] for b in batch])
    classes = torch.stack([b[1] for b in batch])
    bboxes  = torch.stack([b[2] for b in batch])
    return imgs, classes, bboxes


# ══════════════════════════════════════════════════════════════════════════════
#  MODELO — EfficientDet-D2 simplificado con cabeza dual
# ══════════════════════════════════════════════════════════════════════════════

class SmartBinDetector(nn.Module):
    """
    Detector basado en EfficientNet-B2 (backbone de EfficientDet-D2)
    con dos cabezas:
      1. Clasificación: clase del objeto
      2. Regresión   : bounding box (x1, y1, x2, y2) normalizadas

    Para un contenedor de basura escolar donde hay 1 objeto principal
    por frame, esta arquitectura es suficiente y eficiente en CPU.
    """

    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()

        # Backbone EfficientNet-B2 (más ligero que B4, adecuado para detección)
        self.backbone = timm.create_model(
            "efficientnet_b2",
            pretrained=pretrained,
            features_only=True,   # Feature Pyramid compatible
            out_indices=(2, 3, 4) # P3, P4, P5
        )

        # Feature channels de B2 en los 3 niveles
        feat_channels = self.backbone.feature_info.channels()[-3:]  # e.g. [48, 120, 352]
        total_feat_ch = sum(feat_channels)

        # Neck: pooling adaptativo para unificar feature maps
        self.neck = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # Proyección unificada
        self.proj = nn.Sequential(
            nn.Linear(total_feat_ch, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
        )

        # Cabeza de clasificación
        self.cls_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        # Cabeza de regresión de bbox [x1, y1, x2, y2] normalizadas
        self.reg_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
            nn.Sigmoid()   # Salida en [0,1]
        )

    def forward(self, x: torch.Tensor):
        # Feature Pyramid
        features = self.backbone(x)  # Lista de feature maps
        # Tomar los últimos 3 niveles
        feats = features[-3:]

        # Pooling y concatenar
        pooled = [self.neck(f) for f in feats]
        fused  = torch.cat(pooled, dim=1)

        # Proyección
        shared = self.proj(fused)

        # Cabezas
        cls_logits = self.cls_head(shared)
        bbox_pred  = self.reg_head(shared)   # [B, 4] en [0,1]

        return cls_logits, bbox_pred


# ══════════════════════════════════════════════════════════════════════════════
#  LOSS FUNCTION COMBINADA
# ══════════════════════════════════════════════════════════════════════════════

class DetectionLoss(nn.Module):
    """
    Loss combinada:
      total = alpha * cls_loss + beta * reg_loss

    cls_loss: CrossEntropy con label smoothing
    reg_loss: GIoU Loss (mejor que L1/L2 para bboxes)
    """

    def __init__(self, alpha: float = 1.0, beta: float = 2.0):
        super().__init__()
        self.alpha    = alpha
        self.beta     = beta
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    def giou_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Generalized IoU Loss."""
        # Convertir a x1y1x2y2
        px1, py1, px2, py2 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

        # Área de predicción y target
        p_area = (px2 - px1).clamp(0) * (py2 - py1).clamp(0)
        t_area = (tx2 - tx1).clamp(0) * (ty2 - ty1).clamp(0)

        # Intersección
        ix1 = torch.max(px1, tx1)
        iy1 = torch.max(py1, ty1)
        ix2 = torch.min(px2, tx2)
        iy2 = torch.min(py2, ty2)
        inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)

        # Unión
        union = p_area + t_area - inter + 1e-6

        # IoU
        iou = inter / union

        # Caja envolvente más pequeña
        ex1 = torch.min(px1, tx1)
        ey1 = torch.min(py1, ty1)
        ex2 = torch.max(px2, tx2)
        ey2 = torch.max(py2, ty2)
        enc_area = (ex2 - ex1).clamp(0) * (ey2 - ey1).clamp(0) + 1e-6

        # GIoU
        giou = iou - (enc_area - union) / enc_area
        return (1 - giou).mean()

    def forward(self, cls_logits, bbox_pred, cls_targets, bbox_targets):
        cls  = self.cls_loss(cls_logits, cls_targets)
        reg  = self.giou_loss(bbox_pred, bbox_targets)
        return self.alpha * cls + self.beta * reg, cls.item(), reg.item()


# ══════════════════════════════════════════════════════════════════════════════
#  IoU METRIC
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calcula IoU para un batch de bboxes."""
    px1, py1, px2, py2 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

    ix1 = torch.max(px1, tx1)
    iy1 = torch.max(py1, ty1)
    ix2 = torch.min(px2, tx2)
    iy2 = torch.min(py2, ty2)

    inter  = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    p_area = (px2 - px1).clamp(0) * (py2 - py1).clamp(0)
    t_area = (tx2 - tx1).clamp(0) * (ty2 - ty1).clamp(0)
    union  = p_area + t_area - inter + 1e-6

    return (inter / union).mean().item()


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN / EVAL
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    total_loss = cls_sum = reg_sum = 0.0
    correct = total = 0

    pbar = tqdm(loader, desc=f"  Epoch {epoch:03d} [Train]", leave=False,
                bar_format="{l_bar}{bar:28}{r_bar}")

    for imgs, cls_targets, bbox_targets in pbar:
        imgs        = imgs.to(DEVICE, non_blocking=True)
        cls_targets = cls_targets.to(DEVICE, non_blocking=True)
        bbox_targets = bbox_targets.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=USE_AMP):
            cls_logits, bbox_pred = model(imgs)
            loss, c_l, r_l = criterion(cls_logits, bbox_pred, cls_targets, bbox_targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = cls_targets.size(0)
        total_loss += loss.item() * bs
        cls_sum    += c_l * bs
        reg_sum    += r_l * bs
        preds       = cls_logits.argmax(1)
        correct    += (preds == cls_targets).sum().item()
        total      += bs

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.3f}"})

    n = total
    return total_loss/n, correct/n, cls_sum/n, reg_sum/n


@torch.no_grad()
def eval_epoch(model, loader, criterion, split="Val"):
    model.eval()
    total_loss = 0.0
    correct = total = 0
    iou_sum = 0.0
    all_preds, all_labels = [], []

    for imgs, cls_targets, bbox_targets in loader:
        imgs         = imgs.to(DEVICE, non_blocking=True)
        cls_targets  = cls_targets.to(DEVICE, non_blocking=True)
        bbox_targets = bbox_targets.to(DEVICE, non_blocking=True)

        with autocast(enabled=USE_AMP):
            cls_logits, bbox_pred = model(imgs)
            loss, _, _ = criterion(cls_logits, bbox_pred, cls_targets, bbox_targets)

        bs           = cls_targets.size(0)
        total_loss  += loss.item() * bs
        preds        = cls_logits.argmax(1)
        correct     += (preds == cls_targets).sum().item()
        total       += bs
        iou_sum     += compute_iou_batch(bbox_pred, bbox_targets) * bs
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(cls_targets.cpu().numpy())

    n = total
    return total_loss/n, correct/n, iou_sum/n, all_preds, all_labels


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def plot_detection_examples(model, loader, class_names, save_dir, n=6):
    """Visualiza predicciones de detección con bboxes."""
    model.eval()
    inv_mean = torch.tensor([-m/s for m, s in zip(MEAN, STD)])
    inv_std  = torch.tensor([1/s for s in STD])
    inv_norm = T.Normalize(mean=inv_mean, std=inv_std)

    all_imgs, all_cls, all_bbox, all_pred_cls, all_pred_bbox, all_confs = [], [], [], [], [], []

    with torch.no_grad():
        for imgs, cls_t, bbox_t in loader:
            cls_logits, bbox_pred = model(imgs.to(DEVICE))
            probs = torch.softmax(cls_logits, 1)
            confs, preds = probs.max(1)
            for i in range(min(len(imgs), n - len(all_imgs))):
                all_imgs.append(imgs[i])
                all_cls.append(cls_t[i].item())
                all_bbox.append(bbox_t[i])
                all_pred_cls.append(preds[i].item())
                all_pred_bbox.append(bbox_pred[i].cpu())
                all_confs.append(confs[i].item())
            if len(all_imgs) >= n:
                break

    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    fig.suptitle("SmartBin AI — Ejemplos de Detección (Test)", fontsize=12, fontweight="bold")
    axes = np.array(axes).flatten()

    colors_cat = {0: "#2d6a4f", 1: "#f4a261", 2: "#343a40"}

    for idx in range(n):
        img_vis = inv_norm(all_imgs[idx]).clamp(0, 1).permute(1, 2, 0).numpy()
        ax = axes[idx]
        ax.imshow(img_vis)

        H, W = img_vis.shape[:2]

        # Ground truth bbox (verde)
        x1, y1, x2, y2 = all_bbox[idx].numpy()
        rect = patches.Rectangle(
            (x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
            linewidth=2, edgecolor="lime", facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)

        # Predicted bbox (rojo/azul según si es correcto)
        px1, py1, px2, py2 = all_pred_bbox[idx].numpy()
        pred_color = "#00d4ff" if all_pred_cls[idx] == all_cls[idx] else "#ff4757"
        rect2 = patches.Rectangle(
            (px1*W, py1*H), (px2-px1)*W, (py2-py1)*H,
            linewidth=2, edgecolor=pred_color, facecolor="none"
        )
        ax.add_patch(rect2)

        true_name = class_names[all_cls[idx]]
        pred_name = class_names[all_pred_cls[idx]]
        match = "✅" if all_pred_cls[idx] == all_cls[idx] else "❌"
        ax.set_title(
            f"{match} Real: {true_name}\nPred: {pred_name} ({all_confs[idx]:.1%})",
            fontsize=8, color="white"
        )
        ax.axis("off")
        ax.set_facecolor("#1a1a2e")

    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    out = save_dir / "detection_examples.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    print(f"  📊 Ejemplos detección guardados: {out}")


def plot_detector_curves(history, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("SmartBin AI — Curvas Detector (EfficientDet-D2)", fontsize=12, fontweight="bold")
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "b-", label="Train")
    axes[0].plot(epochs, history["val_loss"],   "r-", label="Val")
    axes[0].set_title("Loss Total")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-", label="Train")
    axes[1].plot(epochs, history["val_acc"],   "r-", label="Val")
    axes[1].axhline(CONF_THRESH, color="orange", linestyle="--", label=f"Umbral {CONF_THRESH:.0%}")
    axes[1].set_title("Accuracy Clasificación")
    axes[1].set_ylim(0, 1.05); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_iou"], "g-", label="Val IoU")
    axes[2].axhline(IOU_THRESH, color="orange", linestyle="--", label=f"IoU Umbral {IOU_THRESH}")
    axes[2].set_title("IoU Score (Localización)")
    axes[2].set_ylim(0, 1.05); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out = save_dir / "detector_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Curvas detector guardadas: {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  EXPORTAR A ONNX
# ══════════════════════════════════════════════════════════════════════════════

def export_detector_onnx(model, save_path):
    model.eval()
    dummy = torch.randn(1, 3, DET_SIZE, DET_SIZE).to("cpu")
    model_cpu = model.cpu()

    torch.onnx.export(
        model_cpu, dummy, str(save_path),
        export_params=True, opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["cls_logits", "bbox_pred"],
        dynamic_axes={"input": {0: "batch"}, "cls_logits": {0: "batch"}, "bbox_pred": {0: "batch"}}
    )
    model.to(DEVICE)
    size_mb = save_path.stat().st_size / 1024 / 1024
    print(f"  📦 ONNX detector: {save_path} ({size_mb:.1f} MB)")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def train():
    print("=" * 65)
    print("  SmartBin AI — Entrenamiento del Detector")
    print("  Modelo: EfficientDet-D2 (EfficientNet-B2 backbone)")
    print("=" * 65)
    print(f"\n  Dispositivo: {DEVICE} | AMP: {USE_AMP}")
    print(f"  Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | LR: {LR}")

    # Datasets
    train_dir = AUG_DIR if AUG_DIR.exists() else PROC_DIR / "train"
    train_ds  = WasteDetectionDataset(train_dir,       "train", DET_SIZE)
    val_ds    = WasteDetectionDataset(PROC_DIR / "val", "val",   DET_SIZE)
    test_ds   = WasteDetectionDataset(PROC_DIR / "test","test",  DET_SIZE)
    class_names = CATEGORIES

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=USE_AMP, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=USE_AMP, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, collate_fn=collate_fn)

    # Modelo
    model     = SmartBinDetector(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = DetectionLoss(alpha=1.0, beta=2.0)
    optimizer = optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LR * 0.1},
        {"params": list(model.neck.parameters()) +
                   list(model.proj.parameters()) +
                   list(model.cls_head.parameters()) +
                   list(model.reg_head.parameters()), "lr": LR}
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR*0.01)
    scaler    = GradScaler(enabled=USE_AMP)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros: {total_params:,}")

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [], "val_iou": [],
        "best_epoch": 0,  "best_val_acc": 0.0
    }
    best_weights = copy.deepcopy(model.state_dict())
    patience_ctr = 0
    start = time.time()

    print(f"\n{'─'*70}")
    print(f"  {'Ep':>4} │ {'T-Loss':>8} │ {'T-Acc':>7} │ {'V-Loss':>8} │ {'V-Acc':>7} │ {'V-IoU':>7} │")
    print(f"{'─'*70}")

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc, _, _ = train_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
        v_loss, v_acc, v_iou, v_preds, v_labels = eval_epoch(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)
        history["val_iou"].append(v_iou)

        is_best = v_acc > history["best_val_acc"] + 0.001
        marker  = " ⭐" if is_best else ""
        print(f"  {epoch:>4} │ {t_loss:>8.4f} │ {t_acc:>7.4f} │ {v_loss:>8.4f} │ {v_acc:>7.4f} │ {v_iou:>7.4f} │{marker}")

        if is_best:
            history["best_val_acc"] = v_acc
            history["best_epoch"]   = epoch
            best_weights = copy.deepcopy(model.state_dict())
            patience_ctr = 0
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_acc": v_acc, "val_iou": v_iou, "class_names": class_names
            }, str(CKPT_PATH))
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n  ⏹  Early stopping en epoch {epoch}")
                break

    elapsed = time.time() - start
    print(f"\n  ⏱  Tiempo: {elapsed/60:.1f} min")
    print(f"  🏆 Mejor Val Acc: {history['best_val_acc']:.4f} (epoch {history['best_epoch']})")

    # Restaurar mejor modelo y evaluar en test
    model.load_state_dict(best_weights)
    _, test_acc, test_iou, test_preds, test_labels = eval_epoch(model, test_loader, criterion, "Test")

    print(f"\n{'─'*65}")
    print("  RESULTADOS FINALES — TEST SET")
    print(f"{'─'*65}")
    print(f"  Accuracy clasificación: {test_acc:.4f} ({test_acc:.1%})")
    print(f"  IoU localización       : {test_iou:.4f}")
    print(f"\n{classification_report(test_labels, test_preds, target_names=class_names)}")

    # Visualizaciones
    plot_detector_curves(history, RESULT_DIR)
    plot_detection_examples(model, test_loader, class_names, RESULT_DIR)

    # Guardar métricas
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": "efficientdet_d2_custom",
        "device": str(DEVICE),
        "test_accuracy": test_acc,
        "test_iou": test_iou,
        "best_epoch": history["best_epoch"],
        "elapsed_minutes": round(elapsed/60, 2),
    }
    with open(RESULT_DIR / "detector_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    # Exportar ONNX
    print(f"\n  📦 Exportando detector a ONNX...")
    export_detector_onnx(model, ONNX_PATH)
    import shutil
    shutil.copy2(ONNX_PATH, ROOT / "backend" / "models" / "detector.onnx")

    print(f"\n{'='*65}")
    print(f"  ✅ DETECTOR ENTRENADO")
    print(f"  Accuracy: {test_acc:.1%} | IoU: {test_iou:.4f}")
    if test_acc >= CONF_THRESH:
        print(f"  🎯 ¡Supera el umbral de {CONF_THRESH:.0%}!")
    print(f"  ➡️  Siguiente: python training/train_segmentor.py")
    print(f"{'='*65}")

    return model, test_acc, test_iou


if __name__ == "__main__":
    train()
