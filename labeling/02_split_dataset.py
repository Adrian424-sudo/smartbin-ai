"""
SmartBin AI — Fase 1B: Split Estratificado del Dataset
=======================================================
Divide el dataset raw en train / val / test de forma
estratificada (misma proporción de clases en cada split).

Ejecutar después de 01_organize_dataset.py:
  python labeling/02_split_dataset.py

Proporciones configuradas en config/config.yaml:
  train: 70%  |  val: 15%  |  test: 15%
"""

import os
import sys
import json
import shutil
import random
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH) as f:
    CFG = yaml.safe_load(f)

CATEGORIES    = list(CFG["dataset"]["categories"].keys())
RAW_DIR       = ROOT / CFG["dataset"]["raw_dir"]
PROCESSED_DIR = ROOT / CFG["dataset"]["processed_dir"]
STATS_DIR     = ROOT / CFG["dataset"]["stats_dir"]

TRAIN_RATIO   = CFG["dataset"]["split"]["train"]
VAL_RATIO     = CFG["dataset"]["split"]["val"]
TEST_RATIO    = CFG["dataset"]["split"]["test"]
SEED          = CFG["dataset"]["split"]["seed"]

SPLITS = ["train", "val", "test"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_images(category: str) -> list[Path]:
    """Retorna lista de imágenes de una categoría."""
    cat_dir = RAW_DIR / category
    if not cat_dir.exists():
        return []
    return sorted([
        p for p in cat_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file()
    ])


def stratified_split(files: list[Path], seed: int) -> dict[str, list[Path]]:
    """Divide la lista en train/val/test de forma determinista."""
    random.seed(seed)
    shuffled = files.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    # test = el resto

    return {
        "train": shuffled[:n_train],
        "val":   shuffled[n_train:n_train + n_val],
        "test":  shuffled[n_train + n_val:]
    }


def copy_files(files: list[Path], dst_dir: Path, category: str, split: str) -> int:
    """Copia archivos al directorio de destino con barra de progreso."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in tqdm(files, desc=f"    {split}/{category}", unit="img", leave=False):
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        copied += 1
    return copied


# ── Visualización ─────────────────────────────────────────────────────────────

def plot_split_distribution(split_info: dict):
    """
    Gráfica de barras apiladas mostrando distribución
    train/val/test por categoría.
    """
    cats   = CATEGORIES
    n_cats = len(cats)

    train_counts = [split_info[c]["train"] for c in cats]
    val_counts   = [split_info[c]["val"]   for c in cats]
    test_counts  = [split_info[c]["test"]  for c in cats]

    x = np.arange(n_cats)
    width = 0.5

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SmartBin AI — Split del Dataset", fontsize=14, fontweight="bold")

    # Barras apiladas
    ax = axes[0]
    b1 = ax.bar(x, train_counts, width, label="Train (70%)", color="#4a90d9")
    b2 = ax.bar(x, val_counts,   width, bottom=train_counts, label="Val (15%)", color="#f4a261")
    b3 = ax.bar(x, test_counts,  width,
                bottom=[t + v for t, v in zip(train_counts, val_counts)],
                label="Test (15%)", color="#e63946")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats])
    ax.set_title("Imágenes por Split y Categoría")
    ax.set_ylabel("Número de imágenes")
    ax.legend()

    # Totales por split
    ax2 = axes[1]
    totals = {
        "Train": sum(train_counts),
        "Val":   sum(val_counts),
        "Test":  sum(test_counts)
    }
    colors_split = ["#4a90d9", "#f4a261", "#e63946"]
    ax2.bar(totals.keys(), totals.values(), color=colors_split, edgecolor="white")
    ax2.set_title("Total de Imágenes por Split")
    ax2.set_ylabel("Número de imágenes")
    for i, (k, v) in enumerate(totals.items()):
        ax2.text(i, v + 2, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    out = STATS_DIR / "split_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Gráfica de split guardada: {out}")


# ── Verificación post-split ───────────────────────────────────────────────────

def verify_split() -> bool:
    """Verifica que los archivos se copiaron correctamente."""
    print("\n  🔍 Verificando integridad del split...")
    ok = True
    for split in SPLITS:
        for cat in CATEGORIES:
            split_dir = PROCESSED_DIR / split / cat
            count = len(list(split_dir.glob("*.jpg")))
            if count == 0:
                print(f"  ❌ VACÍO: {split}/{cat}")
                ok = False
    if ok:
        print("  ✅ Verificación pasada — todos los directorios tienen imágenes")
    return ok


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SmartBin AI — Split Estratificado del Dataset")
    print("=" * 60)
    print(f"\n  Seed: {SEED}")
    print(f"  Ratios → Train: {TRAIN_RATIO} | Val: {VAL_RATIO} | Test: {TEST_RATIO}")

    # Limpiar processed si ya existe
    if PROCESSED_DIR.exists():
        print(f"\n  🧹 Limpiando split anterior en {PROCESSED_DIR}...")
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True)

    split_info = {}
    grand_total = 0

    for category in CATEGORIES:
        print(f"\n  📂 Procesando: {category.upper()}")
        files = get_images(category)

        if not files:
            print(f"  ⚠️  Sin imágenes en dataset/raw/{category}/")
            print(f"       Asegúrate de ejecutar 01_organize_dataset.py primero.")
            continue

        print(f"  Total disponible: {len(files)} imágenes")
        splits_dict = stratified_split(files, SEED)

        split_info[category] = {}
        for split_name, split_files in splits_dict.items():
            dst = PROCESSED_DIR / split_name / category
            n = copy_files(split_files, dst, category, split_name)
            split_info[category][split_name] = n
            grand_total += n

    # Resumen
    print("\n" + "=" * 60)
    print("  RESUMEN DEL SPLIT")
    print("=" * 60)
    print(f"\n  {'Categoría':<18} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
    print(f"  {'-'*46}")

    for cat in CATEGORIES:
        if cat in split_info:
            si = split_info[cat]
            total_cat = si["train"] + si["val"] + si["test"]
            print(f"  {cat:<18} {si['train']:>7} {si['val']:>7} {si['test']:>7} {total_cat:>7}")

    print(f"  {'-'*46}")
    total_train = sum(split_info[c]["train"] for c in split_info)
    total_val   = sum(split_info[c]["val"]   for c in split_info)
    total_test  = sum(split_info[c]["test"]  for c in split_info)
    print(f"  {'TOTAL':<18} {total_train:>7} {total_val:>7} {total_test:>7} {grand_total:>7}")

    # Guardar JSON
    split_report = {
        "timestamp": datetime.now().isoformat(),
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "counts": split_info,
        "totals": {
            "train": total_train,
            "val": total_val,
            "test": total_test,
            "grand": grand_total
        }
    }
    report_path = STATS_DIR / "split_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Reporte guardado: {report_path}")

    # Visualización
    if split_info:
        plot_split_distribution(split_info)

    # Verificar
    verify_split()

    print("\n" + "=" * 60)
    print("  ✅ FASE 1B COMPLETADA — Dataset dividido en train/val/test")
    print("  ➡️  Siguiente: python labeling/03_augment_dataset.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
