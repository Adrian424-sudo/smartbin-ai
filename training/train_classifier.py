"""
SmartBin AI — Fase 2A: Entrenamiento del Clasificador
======================================================
Modelo : MobileNetV3-Small (via torchvision)
Tarea  : Clasificación de 3 clases (organico, reciclable, no_reciclable)
Entorno: Google Colab + GPU T4 (también funciona en CPU)

Uso en Colab:
  %%writefile training/train_classifier.py
  [este contenido]

  Luego: !python training/train_classifier.py
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import os, sys, json, time, copy, warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast   # mixed precision para T4
import torchvision.transforms as T
import torchvision.models as models  # <-- IMPORTANTE: Agregado torchvision.models
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm

# ── Detectar entorno ──────────────────────────────────────────────────────────
IN_COLAB = "google.colab" in sys.modules
ROOT = Path("/content/smartbin-ai") if IN_COLAB else Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config" / "config.yaml"
if not CONFIG_PATH.exists():
    # Config mínimo de emergencia si no existe el yaml
    CFG = {
        "dataset": {
            "categories": {
                "organico":      {"id": 0, "label": "Orgánico",       "bin_color": "#2d6a4f"},
                "reciclable":    {"id": 1, "label": "Reciclable",     "bin_color": "#f4a261"},
                "no_reciclable": {"id": 2, "label": "No Reciclable",  "bin_color": "#343a40"},
            },
            "augmented_dir": "dataset/augmented",
            "processed_dir": "dataset/processed",
        },
        "classifier": {
            "backbone": "mobilenet_v3_small", # <-- Actualizado
            "pretrained": True,
            "num_classes": 3,
            "dropout": 0.3,
            "training": {
                "epochs": 50, "batch_size": 32, "learning_rate": 1e-4,
                "weight_decay": 1e-4, "patience": 10, "min_delta": 0.001,
                "confidence_threshold": 0.85,
            },
            "optimizer": {"name": "AdamW", "scheduler": "CosineAnnealingLR", "T_max": 50},
            "paths": {
                "checkpoint": "training/checkpoints/classifier_best.pth",
                "export_onnx": "training/exports/classifier.onnx",
                "results":     "training/results/classifier",
            }
        }
    }
else:
    with open(CONFIG_PATH) as f:
        CFG = yaml.safe_load(f)

# ── Config ────────────────────────────────────────────────────────────────────
CLS_CFG   = CFG["classifier"]
TRAIN_CFG = CLS_CFG["training"]
OPT_CFG   = CLS_CFG["optimizer"]
PATHS_CFG = CLS_CFG["paths"]

CATEGORIES   = list(CFG["dataset"]["categories"].keys())
NUM_CLASSES  = len(CATEGORIES)

# <-- OPTIMIZACIÓN DE ARQUITECTURA: Forzamos la resolución de MobileNet a 224
IMG_SIZE     = 224 

EPOCHS       = TRAIN_CFG["epochs"]
BATCH_SIZE   = TRAIN_CFG["batch_size"]
LR           = TRAIN_CFG["learning_rate"]
WEIGHT_DECAY = TRAIN_CFG["weight_decay"]
PATIENCE     = TRAIN_CFG["patience"]
MIN_DELTA    = TRAIN_CFG["min_delta"]
CONF_THRESH  = TRAIN_CFG["confidence_threshold"]

CKPT_PATH  = ROOT / PATHS_CFG["checkpoint"]
ONNX_PATH  = ROOT / PATHS_CFG["export_onnx"]
RESULT_DIR = ROOT / PATHS_CFG["results"]

CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset dirs
AUG_DIR  = ROOT / CFG["dataset"]["augmented_dir"]   # train
PROC_DIR = ROOT / CFG["dataset"]["processed_dir"]    # val / test

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"  # Mixed precision solo con GPU


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSFORMS
# ══════════════════════════════════════════════════════════════════════════════

# Estadísticas ImageNet
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_transforms = T.Compose([
    T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
    T.RandomGrayscale(p=0.05),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
    T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transforms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET LOADERS
# ══════════════════════════════════════════════════════════════════════════════

def build_loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dir = AUG_DIR
    if not train_dir.exists() or not any(train_dir.iterdir()):
        train_dir = PROC_DIR / "train"
        print(f"  ⚠️  Usando processed/train como fallback")

    train_ds = ImageFolder(str(train_dir), transform=train_transforms)

    class_counts = np.array([
        len(list((train_dir / c).glob("*.jpg"))) for c in train_ds.classes
    ])
    weights_per_class = 1.0 / (class_counts + 1e-6)
    sample_weights = [weights_per_class[label] for _, label in train_ds.samples]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=2, pin_memory=USE_AMP,
        drop_last=True
    )

    val_ds = ImageFolder(str(PROC_DIR / "val"), transform=val_transforms)
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=USE_AMP
    )

    test_ds = ImageFolder(str(PROC_DIR / "test"), transform=val_transforms)
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=USE_AMP
    )

    print(f"\n  📊 Dataset:")
    print(f"     Clases detectadas: {train_ds.classes}")
    print(f"     Train  : {len(train_ds):,} imágenes")
    print(f"     Val    : {len(val_ds):,} imágenes")
    print(f"     Test   : {len(test_ds):,} imágenes")
    print(f"     Pesos/clase (sampler): {dict(zip(train_ds.classes, np.round(weights_per_class,4)))}")

    return train_loader, val_loader, test_loader, train_ds.classes


# ══════════════════════════════════════════════════════════════════════════════
#  MODELO (NUEVO MOTOR: MobileNetV3-Small)
# ══════════════════════════════════════════════════════════════════════════════

class SmartBinClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()

        # Cargar MobileNetV3-Small de torchvision
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)

        # Extraer la cantidad de features de la última capa antes del clasificador
        in_features = self.backbone.classifier[3].in_features

        # Reemplazar ÚNICAMENTE la última capa para que coincida con nuestras 3 clases
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # El backbone ya incluye la cabeza modificada
        logits = self.backbone(x)
        return logits

    def predict_with_confidence(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(x)
        probs  = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        return pred, conf, probs


def build_model() -> SmartBinClassifier:
    model = SmartBinClassifier(
        num_classes=NUM_CLASSES,
        dropout=CLS_CFG["dropout"],
        pretrained=CLS_CFG["pretrained"]
    )
    model = model.to(DEVICE)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  🧠 Modelo: MobileNetV3-Small")
    print(f"     Parámetros totales    : {total_params:,}")
    print(f"     Parámetros entrenables: {trainable_params:,}")
    print(f"     Dispositivo           : {DEVICE}")
    if USE_AMP:
        print(f"     Mixed Precision (AMP) : ✅ activado")

    return model


# ══════════════════════════════════════════════════════════════════════════════
#  LOSS FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def build_criterion() -> nn.Module:
    return nn.CrossEntropyLoss(label_smoothing=0.1).to(DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
#  OPTIMIZER Y SCHEDULER
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer_scheduler(model: nn.Module):
    # En MobileNetV3 de torchvision, la arquitectura se divide en 'features' y 'classifier'
    backbone_params = list(model.backbone.features.parameters())
    head_params     = list(model.backbone.classifier.parameters())

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": LR * 0.1},
        {"params": head_params,     "lr": LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LR * 0.01
    )

    return optimizer, scheduler


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN / EVAL STEPS
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    epoch: int
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"  Epoch {epoch:03d} [Train]", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=USE_AMP):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size  = labels.size(0)
        total_loss += loss.item() * batch_size
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += batch_size

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc" : f"{correct/total:.4f}"
        })

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    split: str = "Val"
) -> tuple[float, float, list, list]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc=f"           [{split}]   ", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)

        with autocast(enabled=USE_AMP):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ══════════════════════════════════════════════════════════════════════════════
#  EARLY STOPPING
# ══════════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = "max"):
        self.patience   = patience
        self.min_delta  = min_delta
        self.mode       = mode
        self.best       = -np.inf if mode == "max" else np.inf
        self.counter    = 0
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        improved = (value > self.best + self.min_delta) if self.mode == "max" \
                   else (value < self.best - self.min_delta)
        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ══════════════════════════════════════════════════════════════════════════════
#  MÉTRICAS Y VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(preds: list, labels: list, class_names: list) -> dict:
    preds_arr  = np.array(preds)
    labels_arr = np.array(labels)

    metrics = {
        "accuracy" : round(accuracy_score(labels_arr, preds_arr), 4),
        "precision": round(precision_score(labels_arr, preds_arr, average="macro", zero_division=0), 4),
        "recall"   : round(recall_score(labels_arr, preds_arr, average="macro", zero_division=0), 4),
        "f1"       : round(f1_score(labels_arr, preds_arr, average="macro", zero_division=0), 4),
        "per_class": {}
    }

    p_per = precision_score(labels_arr, preds_arr, average=None, zero_division=0)
    r_per = recall_score(labels_arr, preds_arr, average=None, zero_division=0)
    f_per = f1_score(labels_arr, preds_arr, average=None, zero_division=0)

    for i, name in enumerate(class_names):
        metrics["per_class"][name] = {
            "precision": round(float(p_per[i]), 4),
            "recall"   : round(float(r_per[i]), 4),
            "f1"       : round(float(f_per[i]), 4),
        }

    return metrics


def plot_training_curves(history: dict, save_dir: Path):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SmartBin AI — Curvas de Entrenamiento (MobileNetV3-Small)",
                 fontsize=13, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", markersize=3, label="Val Loss")
    if history.get("best_epoch"):
        axes[0].axvline(history["best_epoch"], color="green", linestyle="--",
                        linewidth=1, label=f"Mejor epoch ({history['best_epoch']})")
    axes[0].set_title("Loss por Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", markersize=3, label="Train Acc")
    axes[1].plot(epochs, history["val_acc"],   "r-o", markersize=3, label="Val Acc")
    axes[1].axhline(CONF_THRESH, color="orange", linestyle="--",
                    linewidth=1, label=f"Umbral ({CONF_THRESH:.0%})")
    if history.get("best_epoch"):
        axes[1].axvline(history["best_epoch"], color="green", linestyle="--",
                        linewidth=1, label=f"Mejor epoch ({history['best_epoch']})")
    axes[1].set_title("Accuracy por Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = save_dir / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Curvas guardadas: {out}")


def plot_confusion_matrix(preds: list, labels: list, class_names: list, save_dir: Path,
                          title: str = "Confusion Matrix — Test Set"):
    cm     = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, data, fmt, title_suffix in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2%"],
        ["Conteos Absolutos", "Normalizada (por fila)"]
    ):
        sns.heatmap(
            data, ax=ax,
            annot=True, fmt=fmt,
            xticklabels=class_names, yticklabels=class_names,
            cmap="Blues", linewidths=0.5,
            annot_kws={"size": 12}
        )
        ax.set_title(f"Matriz de Confusión — {title_suffix}", fontsize=11)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")

    plt.tight_layout()
    out = save_dir / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Matriz de confusión guardada: {out}")
    return cm


def plot_per_class_metrics(metrics: dict, class_names: list, save_dir: Path):
    precs  = [metrics["per_class"][c]["precision"] for c in class_names]
    recalls = [metrics["per_class"][c]["recall"]    for c in class_names]
    f1s    = [metrics["per_class"][c]["f1"]         for c in class_names]

    x = np.arange(len(class_names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, precs,    w, label="Precision", color="#4a90d9")
    ax.bar(x,     recalls,  w, label="Recall",    color="#f4a261")
    ax.bar(x + w, f1s,      w, label="F1-Score",  color="#2d6a4f")
    ax.axhline(CONF_THRESH, color="red", linestyle="--",
               linewidth=1, label=f"Umbral {CONF_THRESH:.0%}")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("SmartBin AI — Métricas por Clase (Test Set)", fontsize=12)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, alpha=0.2, axis="y")

    for bars in [ax.containers[0], ax.containers[1], ax.containers[2]]:
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    out = save_dir / "per_class_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Métricas por clase guardadas: {out}")


def analyze_errors(
    model: nn.Module,
    loader: DataLoader,
    class_names: list,
    save_dir: Path,
    n_examples: int = 8
):
    model.eval()
    errors = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs_dev = imgs.to(DEVICE)
            logits   = model(imgs_dev)
            probs    = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            for i in range(len(labels)):
                true_l = labels[i].item()
                pred_l = preds[i].item()
                conf   = confs[i].item()
                if pred_l != true_l:
                    errors.append((imgs[i], true_l, pred_l, conf))

            if len(errors) >= n_examples * 3:
                break

    if not errors:
        print("  ✅ Sin errores detectados en la muestra analizada.")
        return

    errors.sort(key=lambda x: x[3], reverse=True)
    errors = errors[:n_examples]

    inv_mean = torch.tensor([-m/s for m, s in zip(MEAN, STD)])
    inv_std  = torch.tensor([1/s for s in STD])
    inv_norm = T.Normalize(mean=inv_mean, std=inv_std)

    cols = min(4, n_examples)
    rows = (n_examples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    fig.suptitle("Análisis de Errores — Falsos Positivos/Negativos (alta confianza)",
                 fontsize=12, fontweight="bold")
    axes = np.array(axes).flatten()

    for idx, (img_t, true_l, pred_l, conf) in enumerate(errors):
        img_vis = inv_norm(img_t).clamp(0, 1).permute(1, 2, 0).numpy()
        ax = axes[idx]
        ax.imshow(img_vis)
        ax.set_title(
            f"Real: {class_names[true_l]}\n"
            f"Pred: {class_names[pred_l]} ({conf:.1%})",
            fontsize=8,
            color="red"
        )
        ax.axis("off")

    for idx in range(len(errors), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    out = save_dir / "error_analysis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Análisis de errores guardado: {out}")
    print(f"     Total errores encontrados: {len(errors)}")


# ══════════════════════════════════════════════════════════════════════════════
#  EXPORTAR A ONNX
# ══════════════════════════════════════════════════════════════════════════════

def export_to_onnx(model: nn.Module, save_path: Path):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    torch.onnx.export(
        model.cpu(),
        dummy.cpu(),
        str(save_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "logits": {0: "batch_size"}
        }
    )
    model.to(DEVICE)

    size_mb = save_path.stat().st_size / 1024 / 1024
    print(f"  📦 ONNX exportado: {save_path} ({size_mb:.1f} MB)")


# ══════════════════════════════════════════════════════════════════════════════
#  LOOP PRINCIPAL DE ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def train():
    print("=" * 65)
    print("  SmartBin AI — Entrenamiento del Clasificador")
    print("  Modelo: MobileNetV3-Small (Ultra-Ligero)")
    print("=" * 65)
    print(f"\n  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dispositivo: {DEVICE}")
    print(f"  Epochs    : {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  LR base   : {LR}")
    print(f"  Umbral conf: {CONF_THRESH:.0%}")

    train_loader, val_loader, test_loader, class_names = build_loaders()

    model     = build_model()
    criterion = build_criterion()
    optimizer, scheduler = build_optimizer_scheduler(model)
    scaler    = GradScaler(enabled=USE_AMP)
    early_stopping = EarlyStopping(patience=PATIENCE, min_delta=MIN_DELTA, mode="max")

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
        "best_epoch": 0,  "best_val_acc": 0.0
    }

    best_model_weights = copy.deepcopy(model.state_dict())
    start_time = time.time()

    print(f"\n{'─'*65}")
    print(f"  {'Epoch':>5} │ {'T-Loss':>8} │ {'T-Acc':>7} │ {'V-Loss':>8} │ {'V-Acc':>7} │ {'LR':>10} │")
    print(f"{'─'*65}")

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
        v_loss, v_acc, v_preds, v_labels = evaluate(model, val_loader, criterion, "Val")
        scheduler.step()

        current_lr = optimizer.param_groups[1]["lr"]

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        is_best = v_acc > history["best_val_acc"] + MIN_DELTA
        marker  = " ⭐" if is_best else ""

        print(f"  {epoch:>5} │ {t_loss:>8.4f} │ {t_acc:>7.4f} │ {v_loss:>8.4f} │ {v_acc:>7.4f} │ {current_lr:>10.2e} │{marker}")

        if is_best:
            history["best_val_acc"] = v_acc
            history["best_epoch"]   = epoch
            best_model_weights = copy.deepcopy(model.state_dict())
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_acc":     v_acc,
                "class_names": class_names,
                "img_size":    IMG_SIZE,
            }, str(CKPT_PATH))

        if early_stopping(v_acc):
            print(f"\n  ⏹  Early stopping en epoch {epoch} (sin mejora por {PATIENCE} epochs)")
            break

    elapsed = time.time() - start_time
    print(f"\n  ⏱  Tiempo total: {elapsed/60:.1f} min")
    print(f"  🏆 Mejor Val Accuracy: {history['best_val_acc']:.4f} (epoch {history['best_epoch']})")

    model.load_state_dict(best_model_weights)

    # ══════════════════════════════════════════════════════════════════════════
    #  EVALUACIÓN FINAL EN TEST SET
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*65}")
    print("  EVALUACIÓN FINAL — TEST SET")
    print(f"{'─'*65}")

    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, "Test")
    metrics = compute_metrics(test_preds, test_labels, class_names)

    print(f"\n  📈 MÉTRICAS FINALES (Test Set)")
    print(f"  {'─'*40}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}  ({metrics['accuracy']:.1%})")
    print(f"  Precision: {metrics['precision']:.4f}  (macro avg)")
    print(f"  Recall   : {metrics['recall']:.4f}  (macro avg)")
    print(f"  F1-Score : {metrics['f1']:.4f}  (macro avg)")
    print(f"\n  Por clase:")
    for cls, m in metrics["per_class"].items():
        flag = "✅" if m["f1"] >= CONF_THRESH else "⚠️ "
        print(f"    {flag} {cls:<18} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}")

    print(f"\n  Classification Report (sklearn):")
    print(classification_report(test_labels, test_preds, target_names=class_names))

    # ══════════════════════════════════════════════════════════════════════════
    #  GUARDAR RESULTADOS Y VISUALIZACIONES
    # ══════════════════════════════════════════════════════════════════════════

    plot_training_curves(history, RESULT_DIR)
    plot_confusion_matrix(test_preds, test_labels, class_names, RESULT_DIR)
    plot_per_class_metrics(metrics, class_names, RESULT_DIR)
    analyze_errors(model, test_loader, class_names, RESULT_DIR)

    metrics_report = {
        "timestamp"      : datetime.now().isoformat(),
        "model"          : "mobilenet_v3_small",
        "device"         : str(DEVICE),
        "best_epoch"     : history["best_epoch"],
        "best_val_acc"   : history["best_val_acc"],
        "test_metrics"   : metrics,
        "training_config": TRAIN_CFG,
        "class_names"    : class_names,
        "conf_threshold" : CONF_THRESH,
        "elapsed_minutes": round(elapsed / 60, 2),
    }

    metrics_path = RESULT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_report, f, indent=2)
    print(f"\n  💾 Métricas guardadas: {metrics_path}")

    # ══════════════════════════════════════════════════════════════════════════
    #  EXPORTAR A ONNX
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n  📦 Exportando a ONNX...")
    export_to_onnx(model, ONNX_PATH)

    backend_model_path = ROOT / "backend" / "models" / "classifier.onnx"
    backend_model_path.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(ONNX_PATH, backend_model_path)
    print(f"  📦 ONNX copiado a backend: {backend_model_path}")

    # ══════════════════════════════════════════════════════════════════════════
    #  RESUMEN FINAL
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print(f"  ✅ ENTRENAMIENTO COMPLETADO")
    print(f"{'='*65}")
    print(f"  Checkpoint : {CKPT_PATH}")
    print(f"  ONNX       : {ONNX_PATH}")
    print(f"  Resultados : {RESULT_DIR}/")
    print(f"\n  Test Accuracy final: {metrics['accuracy']:.1%}")

    if metrics["accuracy"] >= CONF_THRESH:
        print(f"  🎯 ¡SUPERA el umbral de {CONF_THRESH:.0%}! Listo para producción.")
    else:
        print(f"  ⚠️  No alcanza el umbral de {CONF_THRESH:.0%}.")
        print(f"     Considera: más datos, más epochs, o ajustar hiperparámetros.")

    print(f"{'='*65}")

    return model, metrics


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train()