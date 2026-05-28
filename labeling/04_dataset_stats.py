"""
SmartBin AI — Fase 1D: Reporte Final de Estadísticas del Dataset
================================================================
Genera un reporte completo del dataset antes de entrenar:
  - Conteos por split y categoría
  - Distribución de tamaños
  - Calidad de imágenes
  - Reporte HTML navegable

Ejecutar después de 03_augment_dataset.py:
  python labeling/04_dataset_stats.py
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH) as f:
    CFG = yaml.safe_load(f)

CATEGORIES    = list(CFG["dataset"]["categories"].keys())
CAT_CFG       = CFG["dataset"]["categories"]
PROCESSED_DIR = ROOT / CFG["dataset"]["processed_dir"]
AUGMENTED_DIR = ROOT / CFG["dataset"]["augmented_dir"]
STATS_DIR     = ROOT / CFG["dataset"]["stats_dir"]

SPLITS = ["train", "val", "test"]


# ── Conteo de imágenes ────────────────────────────────────────────────────────

def count_images() -> dict:
    """Cuenta imágenes en processed (val/test) y augmented (train)."""
    counts = {}
    for cat in CATEGORIES:
        counts[cat] = {}
        # Train: usar augmented
        aug_dir = AUGMENTED_DIR / cat
        counts[cat]["train"] = len(list(aug_dir.glob("*.jpg"))) if aug_dir.exists() else 0
        # Val / Test: usar processed originales
        for split in ["val", "test"]:
            split_dir = PROCESSED_DIR / split / cat
            counts[cat][split] = len(list(split_dir.glob("*.jpg"))) if split_dir.exists() else 0
    return counts


def sample_brightness_contrast(cat: str, split: str, n: int = 100) -> dict:
    """Muestra distribución de brillo y contraste de una muestra."""
    if split == "train":
        src_dir = AUGMENTED_DIR / cat
    else:
        src_dir = PROCESSED_DIR / split / cat

    files = list(src_dir.glob("*.jpg"))[:n]
    brightnesses, contrasts = [], []

    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            brightnesses.append(float(np.mean(img)))
            contrasts.append(float(np.std(img)))

    return {
        "mean_brightness": round(float(np.mean(brightnesses)), 2) if brightnesses else 0,
        "std_brightness":  round(float(np.std(brightnesses)), 2)  if brightnesses else 0,
        "mean_contrast":   round(float(np.mean(contrasts)), 2)    if contrasts else 0,
    }


# ── Visualizaciones ───────────────────────────────────────────────────────────

def plot_full_summary(counts: dict):
    """Gráfica maestra del dataset completo."""
    cats       = CATEGORIES
    cat_colors = ["#2d6a4f", "#f4a261", "#343a40"]

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("SmartBin AI — Reporte Completo del Dataset", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Barras por split y categoría
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(cats))
    width = 0.25
    for i, (split, color) in enumerate(zip(SPLITS, ["#4a90d9", "#f4a261", "#e63946"])):
        vals = [counts[c].get(split, 0) for c in cats]
        bars = ax1.bar(x + i * width - width, vals, width,
                       label=split.capitalize(), color=color)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     str(v), ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c.capitalize() for c in cats], fontsize=10)
    ax1.set_title("Imágenes por Categoría y Split")
    ax1.set_ylabel("Imágenes")
    ax1.legend()

    # 2. Totales por categoría
    ax2 = fig.add_subplot(gs[0, 2])
    totals_by_cat = [sum(counts[c].values()) for c in cats]
    bars = ax2.bar(range(len(cats)), totals_by_cat, color=cat_colors, edgecolor="white")
    ax2.set_xticks(range(len(cats)))
    ax2.set_xticklabels([c.capitalize() for c in cats], fontsize=9)
    ax2.set_title("Total por Categoría")
    ax2.set_ylabel("Imágenes")
    for bar, v in zip(bars, totals_by_cat):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 str(v), ha="center", fontweight="bold", fontsize=10)

    # 3. Pie train
    ax3 = fig.add_subplot(gs[1, 0])
    train_vals = [counts[c].get("train", 0) for c in cats]
    ax3.pie(train_vals, labels=[c.capitalize() for c in cats],
            colors=cat_colors, autopct="%1.1f%%", startangle=90)
    ax3.set_title("Distribución — Train")

    # 4. Pie val
    ax4 = fig.add_subplot(gs[1, 1])
    val_vals = [counts[c].get("val", 0) for c in cats]
    ax4.pie(val_vals, labels=[c.capitalize() for c in cats],
            colors=cat_colors, autopct="%1.1f%%", startangle=90)
    ax4.set_title("Distribución — Val")

    # 5. Pie test
    ax5 = fig.add_subplot(gs[1, 2])
    test_vals = [counts[c].get("test", 0) for c in cats]
    ax5.pie(test_vals, labels=[c.capitalize() for c in cats],
            colors=cat_colors, autopct="%1.1f%%", startangle=90)
    ax5.set_title("Distribución — Test")

    out = STATS_DIR / "full_dataset_report.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Reporte visual guardado: {out}")
    return out


# ── Reporte HTML ──────────────────────────────────────────────────────────────

def generate_html_report(counts: dict, quality: dict, img_path: Path):
    """Genera un reporte HTML navegable del dataset."""

    total_train = sum(counts[c].get("train", 0) for c in CATEGORIES)
    total_val   = sum(counts[c].get("val",   0) for c in CATEGORIES)
    total_test  = sum(counts[c].get("test",  0) for c in CATEGORIES)
    grand_total = total_train + total_val + total_test

    cat_rows = ""
    for cat in CATEGORIES:
        cfg_cat = CAT_CFG[cat]
        train = counts[cat].get("train", 0)
        val   = counts[cat].get("val",   0)
        test  = counts[cat].get("test",  0)
        total = train + val + test
        color = cfg_cat["bin_color"]
        emoji = cfg_cat["bin_emoji"]
        cat_rows += f"""
        <tr>
          <td><span class="dot" style="background:{color}"></span>
              {emoji} {cfg_cat['label']}</td>
          <td>{train:,}</td>
          <td>{val:,}</td>
          <td>{test:,}</td>
          <td><strong>{total:,}</strong></td>
        </tr>"""

    quality_rows = ""
    for cat in CATEGORIES:
        q = quality.get(cat, {})
        quality_rows += f"""
        <tr>
          <td>{cat.capitalize()}</td>
          <td>{q.get('mean_brightness', 'N/A')}</td>
          <td>{q.get('std_brightness',  'N/A')}</td>
          <td>{q.get('mean_contrast',   'N/A')}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>SmartBin AI — Reporte Dataset</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', sans-serif; background: #0f1117; color: #e0e0e0; padding: 2rem; }}
    h1 {{ font-size: 2rem; color: #4fc3f7; margin-bottom: 0.25rem; }}
    h2 {{ font-size: 1.2rem; color: #81c784; margin: 2rem 0 1rem; border-bottom: 1px solid #333; padding-bottom: 0.5rem; }}
    .subtitle {{ color: #888; margin-bottom: 2rem; font-size: 0.9rem; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }}
    .card {{ background: #1e2130; border-radius: 10px; padding: 1.5rem; text-align: center; border: 1px solid #2a2d3e; }}
    .card .value {{ font-size: 2.2rem; font-weight: 700; color: #4fc3f7; }}
    .card .label {{ font-size: 0.85rem; color: #888; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e2130; border-radius: 10px; overflow: hidden; }}
    th {{ background: #2a2d3e; padding: 0.8rem 1rem; text-align: left; font-size: 0.85rem; color: #888; text-transform: uppercase; letter-spacing: 0.05em; }}
    td {{ padding: 0.8rem 1rem; border-bottom: 1px solid #2a2d3e; font-size: 0.95rem; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #252838; }}
    .dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 8px; vertical-align: middle; }}
    img.report-img {{ width: 100%; max-width: 900px; border-radius: 12px; margin-top: 1rem; border: 1px solid #2a2d3e; }}
    .badge {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 600; background: #1a3a2a; color: #81c784; }}
    footer {{ margin-top: 3rem; color: #555; font-size: 0.8rem; text-align: center; }}
  </style>
</head>
<body>
  <h1>🗑️ SmartBin AI</h1>
  <p class="subtitle">Reporte del Dataset — Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

  <div class="cards">
    <div class="card"><div class="value">{grand_total:,}</div><div class="label">Total Imágenes</div></div>
    <div class="card"><div class="value">{total_train:,}</div><div class="label">Train</div></div>
    <div class="card"><div class="value">{total_val:,}</div><div class="label">Validación</div></div>
    <div class="card"><div class="value">{total_test:,}</div><div class="label">Test</div></div>
  </div>

  <h2>📊 Distribución por Categoría</h2>
  <table>
    <thead><tr><th>Categoría</th><th>Train</th><th>Val</th><th>Test</th><th>Total</th></tr></thead>
    <tbody>
      {cat_rows}
      <tr style="background:#2a2d3e">
        <td><strong>TOTAL</strong></td>
        <td><strong>{total_train:,}</strong></td>
        <td><strong>{total_val:,}</strong></td>
        <td><strong>{total_test:,}</strong></td>
        <td><strong>{grand_total:,}</strong></td>
      </tr>
    </tbody>
  </table>

  <h2>🔬 Calidad de Imágenes (muestra de train)</h2>
  <table>
    <thead><tr><th>Categoría</th><th>Brillo Medio</th><th>Std Brillo</th><th>Contraste Medio</th></tr></thead>
    <tbody>{quality_rows}</tbody>
  </table>

  <h2>📈 Visualización del Dataset</h2>
  <img class="report-img" src="full_dataset_report.png" alt="Dataset Report">

  <footer>SmartBin AI © {datetime.now().year} — Dataset Pipeline v1.0</footer>
</body>
</html>"""

    out = STATS_DIR / "dataset_report.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  🌐 Reporte HTML guardado: {out}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SmartBin AI — Estadísticas Finales del Dataset")
    print("=" * 60)

    # Conteos
    print("\n  Contando imágenes...")
    counts = count_images()

    # Calidad
    print("  Analizando calidad...")
    quality = {}
    for cat in CATEGORIES:
        quality[cat] = sample_brightness_contrast(cat, "train", n=50)

    # Resumen en consola
    print("\n" + "=" * 60)
    print("  DISTRIBUCIÓN FINAL DEL DATASET")
    print("=" * 60)
    print(f"\n  {'Categoría':<18} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
    print(f"  {'-'*46}")

    grand = 0
    for cat in CATEGORIES:
        tr = counts[cat].get("train", 0)
        va = counts[cat].get("val",   0)
        te = counts[cat].get("test",  0)
        to = tr + va + te
        grand += to
        print(f"  {cat:<18} {tr:>7} {va:>7} {te:>7} {to:>7}")

    total_tr = sum(counts[c].get("train", 0) for c in CATEGORIES)
    total_va = sum(counts[c].get("val",   0) for c in CATEGORIES)
    total_te = sum(counts[c].get("test",  0) for c in CATEGORIES)
    print(f"  {'-'*46}")
    print(f"  {'TOTAL':<18} {total_tr:>7} {total_va:>7} {total_te:>7} {grand:>7}")

    # Guardar JSON final
    final_report = {
        "timestamp": datetime.now().isoformat(),
        "counts": counts,
        "quality": quality,
        "totals": {
            "train": total_tr,
            "val": total_va,
            "test": total_te,
            "grand": grand
        }
    }
    rp = STATS_DIR / "final_dataset_report.json"
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 JSON guardado: {rp}")

    # Visualizaciones
    print("\n  Generando visualizaciones...")
    img_path = plot_full_summary(counts)
    generate_html_report(counts, quality, img_path)

    print("\n" + "=" * 60)
    print("  ✅ FASE 1D COMPLETADA — Dataset listo para entrenar")
    print(f"  📦 Total imágenes: {grand:,}")
    print(f"  🌐 Abre: dataset/stats/dataset_report.html")
    print("  ➡️  Siguiente: python training/train_classifier.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
