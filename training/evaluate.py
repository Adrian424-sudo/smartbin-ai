"""
SmartBin AI — Fase 2D: Evaluación Final y Reporte Completo de Métricas
=======================================================================
Carga los 3 modelos entrenados y genera el reporte completo:
  ✅ Accuracy, Precision, Recall, F1 (macro y por clase)
  ✅ Matriz de confusión (absoluta + normalizada)
  ✅ Análisis de falsos positivos / falsos negativos
  ✅ Curvas ROC y Precision-Recall
  ✅ Reporte HTML final navegable

Uso en Colab:
  !python training/evaluate.py
"""

import sys, json, warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
import timm

# ── Paths ─────────────────────────────────────────────────────────────────────
IN_COLAB = "google.colab" in sys.modules
ROOT = Path("/content/smartbin-ai") if IN_COLAB else Path(__file__).resolve().parent.parent

CATEGORIES  = ["organico", "reciclable", "no_reciclable"]
CAT_LABELS  = {"organico": "Orgánico", "reciclable": "Reciclable", "no_reciclable": "No Reciclable"}
NUM_CLASSES = 3
IMG_SIZE    = 224
CONF_THRESH = 0.85

PROC_DIR    = ROOT / "dataset" / "processed"
RESULT_DIR  = ROOT / "training" / "results" / "evaluation"
CLS_CKPT    = ROOT / "training" / "checkpoints" / "classifier_best.pth"
DET_CKPT    = ROOT / "training" / "checkpoints" / "detector_best.pth"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CAT_COLORS = ["#2d6a4f", "#f4a261", "#343a40"]


# ══════════════════════════════════════════════════════════════════════════════
#  CARGAR CLASIFICADOR
# ══════════════════════════════════════════════════════════════════════════════

class SmartBinClassifier(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False,
                                          num_classes=0, global_pool="avg")
        in_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 128),          nn.GELU(), nn.Dropout(dropout/2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_classifier():
    model = SmartBinClassifier(NUM_CLASSES).to(DEVICE)
    if CLS_CKPT.exists():
        ckpt = torch.load(str(CLS_CKPT), map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print(f"  ✅ Clasificador cargado (epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f})")
    else:
        print(f"  ⚠️  Checkpoint no encontrado: {CLS_CKPT}")
        print(f"       Ejecuta train_classifier.py primero.")
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET TEST
# ══════════════════════════════════════════════════════════════════════════════

def build_test_loader():
    test_transforms = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    test_ds = ImageFolder(str(PROC_DIR / "test"), transform=test_transforms)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                             num_workers=2, pin_memory=USE_AMP)
    print(f"  📊 Test set: {len(test_ds)} imágenes | Clases: {test_ds.classes}")
    return test_loader, test_ds.classes


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCIA COMPLETA CON PROBABILIDADES
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(model, loader):
    """
    Retorna:
      all_preds   : [N] int — clase predicha
      all_labels  : [N] int — clase real
      all_probs   : [N, C] float — probabilidades softmax
      all_confs   : [N] float — confianza máxima
      all_imgs    : [N, C, H, W] tensor — imágenes (para visualización)
    """
    all_preds, all_labels, all_probs, all_confs, all_imgs = [], [], [], [], []

    for imgs, labels in tqdm(loader, desc="  Inferencia test", leave=False):
        imgs_dev = imgs.to(DEVICE, non_blocking=True)
        with autocast(enabled=USE_AMP):
            logits = model(imgs_dev)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.append(probs.cpu().numpy())
        all_confs.extend(confs.cpu().numpy())
        all_imgs.append(imgs)

    return (
        np.array(all_preds),
        np.array(all_labels),
        np.vstack(all_probs),
        np.array(all_confs),
        torch.cat(all_imgs, dim=0)
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MÉTRICAS
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_metrics(preds, labels, probs, class_names):
    """Calcula todas las métricas requeridas por el proyecto."""

    # Solo predicciones con confianza >= umbral
    confs = probs.max(axis=1)
    high_conf_mask = confs >= CONF_THRESH
    n_high_conf = high_conf_mask.sum()
    pct_high_conf = n_high_conf / len(preds) * 100

    metrics = {
        "global": {
            "accuracy":  round(accuracy_score(labels, preds), 4),
            "precision": round(precision_score(labels, preds, average="macro", zero_division=0), 4),
            "recall":    round(recall_score(labels, preds, average="macro", zero_division=0), 4),
            "f1":        round(f1_score(labels, preds, average="macro", zero_division=0), 4),
            "n_samples": int(len(preds)),
            "n_high_confidence": int(n_high_conf),
            "pct_high_confidence": round(float(pct_high_conf), 2),
        },
        "per_class": {}
    }

    # Weighted avg
    metrics["global"]["accuracy_weighted"]  = round(accuracy_score(labels, preds), 4)
    metrics["global"]["precision_weighted"] = round(
        precision_score(labels, preds, average="weighted", zero_division=0), 4)
    metrics["global"]["recall_weighted"]    = round(
        recall_score(labels, preds, average="weighted", zero_division=0), 4)
    metrics["global"]["f1_weighted"]        = round(
        f1_score(labels, preds, average="weighted", zero_division=0), 4)

    # Por clase
    p_per = precision_score(labels, preds, average=None, zero_division=0)
    r_per = recall_score(labels, preds, average=None, zero_division=0)
    f_per = f1_score(labels, preds, average=None, zero_division=0)
    support = np.bincount(labels, minlength=NUM_CLASSES)

    for i, name in enumerate(class_names):
        metrics["per_class"][name] = {
            "precision": round(float(p_per[i]), 4),
            "recall":    round(float(r_per[i]), 4),
            "f1":        round(float(f_per[i]), 4),
            "support":   int(support[i]),
            "above_threshold": bool(f_per[i] >= CONF_THRESH)
        }

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def plot_master_report(preds, labels, probs, metrics, class_names, save_dir):
    """Reporte visual maestro en una sola figura de 3x3."""
    cm      = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.4)
    fig.suptitle(
        f"SmartBin AI — Reporte Completo de Evaluación\n{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        fontsize=14, fontweight="bold", color="white"
    )

    plt.rcParams.update({"axes.facecolor": "#1e2130", "axes.labelcolor": "white",
                         "xtick.color": "white", "ytick.color": "white",
                         "text.color": "white", "axes.titlecolor": "white"})

    # ── 1. Confusion Matrix (absoluta) ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm, ax=ax1, annot=True, fmt="d",
                xticklabels=[c[:8] for c in class_names],
                yticklabels=[c[:8] for c in class_names],
                cmap="Blues", linewidths=0.5, annot_kws={"size": 12},
                cbar_kws={"shrink": 0.8})
    ax1.set_title("Matriz de Confusión\n(Conteos)", fontsize=10)
    ax1.set_xlabel("Predicho"); ax1.set_ylabel("Real")

    # ── 2. Confusion Matrix (normalizada) ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    sns.heatmap(cm_norm, ax=ax2, annot=True, fmt=".2%",
                xticklabels=[c[:8] for c in class_names],
                yticklabels=[c[:8] for c in class_names],
                cmap="Greens", linewidths=0.5, annot_kws={"size": 11},
                cbar_kws={"shrink": 0.8})
    ax2.set_title("Matriz de Confusión\n(Normalizada)", fontsize=10)
    ax2.set_xlabel("Predicho"); ax2.set_ylabel("Real")

    # ── 3. Métricas por clase (barras) ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    x   = np.arange(len(class_names))
    w   = 0.28
    precs   = [metrics["per_class"][c]["precision"] for c in class_names]
    recalls = [metrics["per_class"][c]["recall"]    for c in class_names]
    f1s     = [metrics["per_class"][c]["f1"]        for c in class_names]
    ax3.bar(x - w, precs,    w, label="Precision", color="#4a90d9")
    ax3.bar(x,     recalls,  w, label="Recall",    color="#f4a261")
    ax3.bar(x + w, f1s,      w, label="F1",        color="#2d6a4f")
    ax3.axhline(CONF_THRESH, color="#ff4757", linestyle="--",
                linewidth=1.5, label=f"Umbral {CONF_THRESH:.0%}")
    ax3.set_xticks(x); ax3.set_xticklabels([c[:8] for c in class_names], fontsize=9)
    ax3.set_ylim(0, 1.1); ax3.set_title("Métricas por Clase", fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.2, axis="y")

    # ── 4. Curva ROC (one-vs-rest) ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    labels_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))
    colors_roc = ["#4a90d9", "#f4a261", "#2d6a4f"]
    for i, (cls, color) in enumerate(zip(class_names, colors_roc)):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax4.plot(fpr, tpr, color=color, lw=2, label=f"{cls[:8]} AUC={roc_auc:.3f}")
    ax4.plot([0, 1], [0, 1], "w--", lw=1)
    ax4.set_xlim([0, 1]); ax4.set_ylim([0, 1.05])
    ax4.set_title("Curva ROC (OvR)", fontsize=10)
    ax4.set_xlabel("FPR"); ax4.set_ylabel("TPR")
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.2)

    # ── 5. Curva Precision-Recall ─────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    for i, (cls, color) in enumerate(zip(class_names, colors_roc)):
        prec, rec, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
        ap = average_precision_score(labels_bin[:, i], probs[:, i])
        ax5.plot(rec, prec, color=color, lw=2, label=f"{cls[:8]} AP={ap:.3f}")
    ax5.set_title("Precision-Recall Curve", fontsize=10)
    ax5.set_xlabel("Recall"); ax5.set_ylabel("Precision")
    ax5.set_xlim([0, 1]); ax5.set_ylim([0, 1.05])
    ax5.legend(fontsize=8); ax5.grid(True, alpha=0.2)

    # ── 6. Distribución de confianza ──────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    confs = probs.max(axis=1)
    correct_mask = preds == labels
    ax6.hist(confs[correct_mask],  bins=30, alpha=0.7, color="#2d6a4f", label="Correctas")
    ax6.hist(confs[~correct_mask], bins=30, alpha=0.7, color="#ff4757",  label="Erróneas")
    ax6.axvline(CONF_THRESH, color="orange", linestyle="--", lw=2, label=f"Umbral {CONF_THRESH:.0%}")
    ax6.set_title("Distribución de Confianza", fontsize=10)
    ax6.set_xlabel("Confianza (softmax max)"); ax6.set_ylabel("Frecuencia")
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.2)

    # ── 7. Resumen global (tabla de métricas) ─────────────────────────────────
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis("off")

    g  = metrics["global"]
    pc = metrics["per_class"]
    table_data = [
        ["Métrica", "Global (macro)", "Orgánico", "Reciclable", "No Reciclable", "Umbral 85%"],
        ["Accuracy",  f"{g['accuracy']:.4f}",  "—", "—", "—",
         "✅" if g["accuracy"] >= CONF_THRESH else "⚠️"],
        ["Precision", f"{g['precision']:.4f}",
         f"{pc['organico']['precision']:.4f}",
         f"{pc['reciclable']['precision']:.4f}",
         f"{pc['no_reciclable']['precision']:.4f}",
         "✅" if g["precision"] >= CONF_THRESH else "⚠️"],
        ["Recall",    f"{g['recall']:.4f}",
         f"{pc['organico']['recall']:.4f}",
         f"{pc['reciclable']['recall']:.4f}",
         f"{pc['no_reciclable']['recall']:.4f}",
         "✅" if g["recall"] >= CONF_THRESH else "⚠️"],
        ["F1-Score",  f"{g['f1']:.4f}",
         f"{pc['organico']['f1']:.4f}",
         f"{pc['reciclable']['f1']:.4f}",
         f"{pc['no_reciclable']['f1']:.4f}",
         "✅" if g["f1"] >= CONF_THRESH else "⚠️"],
    ]

    tbl = ax7.table(
        cellText=table_data[1:],
        colLabels=table_data[0],
        loc="center", cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.2)

    # Colorear encabezado
    for j in range(6):
        tbl[(0, j)].set_facecolor("#2a2d3e")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    ax7.set_title("Resumen de Métricas — Test Set", fontsize=11, pad=20)

    plt.rcParams.update(matplotlib.rcParamsDefault)
    out = save_dir / "master_evaluation_report.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  📊 Reporte maestro guardado: {out}")
    return out


def plot_fp_fn_analysis(preds, labels, probs, imgs_tensor, class_names, save_dir):
    """Análisis visual de Falsos Positivos y Falsos Negativos."""
    inv_mean = torch.tensor([-m/s for m, s in zip(MEAN, STD)])
    inv_std  = torch.tensor([1/s for s in STD])
    inv_norm = T.Normalize(mean=inv_mean, std=inv_std)

    confs = probs.max(axis=1)

    # Encontrar FP y FN con alta confianza (los peores errores)
    errors = [
        (i, labels[i], preds[i], confs[i])
        for i in range(len(preds))
        if preds[i] != labels[i] and confs[i] >= 0.5
    ]
    errors.sort(key=lambda x: x[3], reverse=True)

    n_show = min(12, len(errors))
    if n_show == 0:
        print("  ✅ Sin errores con confianza ≥ 50%")
        return

    cols = 4
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.8))
    fig.suptitle(
        f"Análisis de Errores — Falsos Positivos/Negativos\n"
        f"(Ordenados por confianza descendente — peores primero)",
        fontsize=11, fontweight="bold"
    )
    axes = np.array(axes).flatten()

    for idx, (img_idx, true_l, pred_l, conf) in enumerate(errors[:n_show]):
        img_vis = inv_norm(imgs_tensor[img_idx]).clamp(0, 1).permute(1, 2, 0).numpy()
        ax = axes[idx]
        ax.imshow(img_vis)

        # Probabilidades como barras
        probs_row = probs[img_idx]
        bar_text  = " | ".join([f"{class_names[i][:4]}: {probs_row[i]:.2f}"
                                 for i in range(NUM_CLASSES)])

        ax.set_title(
            f"REAL: {class_names[true_l]}\n"
            f"PRED: {class_names[pred_l]} ({conf:.1%})\n"
            f"{bar_text}",
            fontsize=7, color="#ff4757" if true_l != pred_l else "green"
        )
        ax.axis("off")

        # Borde rojo para errores
        for spine in ax.spines.values():
            spine.set_edgecolor("#ff4757")
            spine.set_linewidth(3)

    for idx in range(n_show, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    out = save_dir / "fp_fn_analysis.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  📊 Análisis FP/FN guardado: {out} ({n_show} ejemplos)")


def plot_confidence_by_class(preds, labels, probs, class_names, save_dir):
    """Box plot de distribución de confianza por clase."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Distribución de Confianza por Clase", fontsize=12)

    confs = probs.max(axis=1)

    # Por clase real
    data_real = [confs[labels == i] for i in range(NUM_CLASSES)]
    axes[0].boxplot(data_real, labels=[c[:10] for c in class_names],
                    patch_artist=True,
                    boxprops=dict(facecolor="#4a90d9", alpha=0.7))
    axes[0].axhline(CONF_THRESH, color="red", linestyle="--", label=f"Umbral {CONF_THRESH:.0%}")
    axes[0].set_title("Confianza por Clase Real")
    axes[0].set_ylabel("Confianza")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Correctas vs erróneas
    correct_mask = preds == labels
    axes[1].hist(confs[correct_mask],  bins=25, alpha=0.7, color="#2d6a4f",
                 label=f"Correctas (n={correct_mask.sum()})", density=True)
    axes[1].hist(confs[~correct_mask], bins=25, alpha=0.7, color="#ff4757",
                 label=f"Erróneas (n={(~correct_mask).sum()})", density=True)
    axes[1].axvline(CONF_THRESH, color="orange", linestyle="--", lw=2,
                    label=f"Umbral {CONF_THRESH:.0%}")
    axes[1].set_title("Confianza: Correctas vs Erróneas")
    axes[1].set_xlabel("Confianza"); axes[1].set_ylabel("Densidad")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = save_dir / "confidence_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Distribución confianza guardada: {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  REPORTE HTML FINAL
# ══════════════════════════════════════════════════════════════════════════════

def generate_html_report(metrics, class_names, report_img_path, save_dir):
    g  = metrics["global"]
    pc = metrics["per_class"]

    def badge(val, thresh=CONF_THRESH):
        color = "#2d6a4f" if val >= thresh else "#c0392b"
        icon  = "✅" if val >= thresh else "⚠️"
        return f'<span style="background:{color};padding:2px 8px;border-radius:4px;color:white;font-size:0.8rem">{icon} {val:.4f}</span>'

    class_rows = ""
    for cat in class_names:
        m     = pc[cat]
        label = CAT_LABELS.get(cat, cat)
        class_rows += f"""
        <tr>
          <td>{label}</td>
          <td>{badge(m['precision'])}</td>
          <td>{badge(m['recall'])}</td>
          <td>{badge(m['f1'])}</td>
          <td>{m['support']}</td>
          <td>{'✅' if m['above_threshold'] else '⚠️'}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>SmartBin AI — Evaluación Final</title>
  <style>
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:'Segoe UI',sans-serif; background:#0f1117; color:#e0e0e0; padding:2rem; }}
    h1 {{ font-size:2rem; color:#4fc3f7; margin-bottom:.25rem; }}
    h2 {{ font-size:1.15rem; color:#81c784; margin:2rem 0 1rem;
          border-bottom:1px solid #2a2d3e; padding-bottom:.5rem; }}
    .sub {{ color:#888; font-size:.9rem; margin-bottom:2rem; }}
    .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-bottom:2rem; }}
    .card {{ background:#1e2130; border-radius:10px; padding:1.5rem; text-align:center;
             border:1px solid #2a2d3e; }}
    .card .val {{ font-size:2rem; font-weight:700; }}
    .card .lbl {{ font-size:.8rem; color:#888; margin-top:.25rem; }}
    .green {{ color:#81c784; }} .blue {{ color:#4fc3f7; }}
    .orange {{ color:#ffd166; }} .red {{ color:#ff7675; }}
    table {{ width:100%; border-collapse:collapse; background:#1e2130;
             border-radius:10px; overflow:hidden; margin-bottom:2rem; }}
    th {{ background:#2a2d3e; padding:.75rem 1rem; text-align:left;
          font-size:.8rem; color:#888; text-transform:uppercase; }}
    td {{ padding:.75rem 1rem; border-bottom:1px solid #2a2d3e; font-size:.9rem; }}
    tr:hover td {{ background:#252838; }}
    img.report {{ width:100%; border-radius:12px; border:1px solid #2a2d3e; margin:1rem 0; }}
    .thresh {{ display:inline-block; background:#1a3a2a; color:#81c784;
               padding:.2rem .6rem; border-radius:4px; font-size:.8rem; font-weight:600; }}
    footer {{ margin-top:3rem; color:#555; font-size:.8rem; text-align:center; }}
    .alert {{ background:rgba(0,212,255,.06); border:1px solid rgba(0,212,255,.2);
              border-radius:8px; padding:1rem 1.2rem; margin:1rem 0; }}
  </style>
</head>
<body>
<h1>🗑️ SmartBin AI — Evaluación Final</h1>
<p class="sub">Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
   Umbral de confianza: <span class="thresh">≥{CONF_THRESH:.0%}</span> |
   Test set: {g['n_samples']} imágenes</p>

<div class="cards">
  <div class="card"><div class="val green">{g['accuracy']:.1%}</div><div class="lbl">Accuracy</div></div>
  <div class="card"><div class="val blue">{g['precision']:.1%}</div><div class="lbl">Precision (macro)</div></div>
  <div class="card"><div class="val orange">{g['recall']:.1%}</div><div class="lbl">Recall (macro)</div></div>
  <div class="card"><div class="val {'green' if g['f1'] >= CONF_THRESH else 'red'}">{g['f1']:.1%}</div><div class="lbl">F1-Score (macro)</div></div>
</div>

<div class="alert">
  📊 <strong>{g['pct_high_confidence']:.1f}%</strong> de las predicciones superan el umbral
  de confianza del {CONF_THRESH:.0%} ({g['n_high_confidence']:,} de {g['n_samples']:,} muestras).
</div>

<h2>📋 Métricas por Clase</h2>
<table>
  <thead><tr><th>Categoría</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Muestras</th><th>≥85%</th></tr></thead>
  <tbody>
    {class_rows}
    <tr style="background:#2a2d3e">
      <td><strong>Global (macro)</strong></td>
      <td>{badge(g['precision'])}</td>
      <td>{badge(g['recall'])}</td>
      <td>{badge(g['f1'])}</td>
      <td>{g['n_samples']}</td>
      <td>{'✅' if g['f1'] >= CONF_THRESH else '⚠️'}</td>
    </tr>
  </tbody>
</table>

<h2>📈 Reporte Visual Completo</h2>
<img class="report" src="master_evaluation_report.png" alt="Reporte maestro">

<h2>🔬 Desglose Adicional</h2>
<img class="report" src="fp_fn_analysis.png" alt="FP FN">
<img class="report" src="confidence_distribution.png" alt="Confianza">

<footer>SmartBin AI © {datetime.now().year} — Sistema de Clasificación de Residuos Escolares</footer>
</body>
</html>"""

    out = save_dir / "evaluation_report.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  🌐 Reporte HTML: {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  SmartBin AI — Evaluación Final Completa")
    print("=" * 65)
    print(f"\n  Dispositivo: {DEVICE}")

    # Cargar modelo y datos
    print("\n  Cargando clasificador...")
    model = load_classifier()

    print("\n  Cargando test set...")
    test_loader, class_names = build_test_loader()

    # Inferencia
    print("\n  Ejecutando inferencia en test set...")
    preds, labels, probs, confs, imgs_tensor = run_inference(model, test_loader)

    # Métricas
    print("\n  Calculando métricas...")
    metrics = compute_all_metrics(preds, labels, probs, class_names)

    # Imprimir en consola
    g = metrics["global"]
    print(f"\n{'─'*65}")
    print("  RESULTADOS FINALES")
    print(f"{'─'*65}")
    print(f"  Accuracy  : {g['accuracy']:.4f}  ({g['accuracy']:.1%})")
    print(f"  Precision : {g['precision']:.4f}  (macro)")
    print(f"  Recall    : {g['recall']:.4f}  (macro)")
    print(f"  F1-Score  : {g['f1']:.4f}  (macro)")
    print(f"\n  Confianza ≥{CONF_THRESH:.0%}: {g['pct_high_confidence']:.1f}% de predicciones")
    print(f"\n  Por clase:")
    for cls in class_names:
        m = metrics["per_class"][cls]
        flag = "✅" if m["f1"] >= CONF_THRESH else "⚠️ "
        print(f"    {flag} {cls:<18} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  (n={m['support']})")

    print(f"\n  Classification Report completo:")
    print(classification_report(labels, preds, target_names=class_names))

    # Visualizaciones
    print("\n  Generando visualizaciones...")
    report_img = plot_master_report(preds, labels, probs, metrics, class_names, RESULT_DIR)
    plot_fp_fn_analysis(preds, labels, probs, imgs_tensor, class_names, RESULT_DIR)
    plot_confidence_by_class(preds, labels, probs, class_names, RESULT_DIR)
    generate_html_report(metrics, class_names, report_img, RESULT_DIR)

    # Guardar JSON
    metrics["timestamp"]   = datetime.now().isoformat()
    metrics["class_names"] = class_names
    metrics["conf_threshold"] = CONF_THRESH

    out_json = RESULT_DIR / "final_metrics.json"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  💾 Métricas JSON: {out_json}")

    print(f"\n{'='*65}")
    if g["f1"] >= CONF_THRESH:
        print(f"  🎯 F1={g['f1']:.1%} — ¡SUPERA el umbral de {CONF_THRESH:.0%}!")
        print(f"  ✅ Modelo listo para producción.")
    else:
        print(f"  ⚠️  F1={g['f1']:.1%} — No alcanza el umbral de {CONF_THRESH:.0%}.")
        print(f"  → Considera más epochs o más datos de augmentación.")

    print(f"\n  📂 Resultados en: {RESULT_DIR}/")
    print(f"  🌐 Abre: {RESULT_DIR}/evaluation_report.html")
    print(f"\n  ➡️  Siguiente: python backend/main.py")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
