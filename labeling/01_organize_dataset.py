"""
SmartBin AI — Fase 1: Organización del Dataset Raw
===================================================
Coloca tus imágenes en:
  dataset/raw/organico/       → ~500 imágenes
  dataset/raw/reciclable/     → ~500 imágenes
  dataset/raw/no_reciclable/  → ~500 imágenes

Luego ejecuta:
  python labeling/01_organize_dataset.py

Este script:
  1. Verifica y renombra imágenes de forma consistente
  2. Valida que sean imágenes legibles
  3. Genera estadísticas iniciales del dataset
  4. Detecta y elimina duplicados (hash MD5)
  5. Redimensiona a resolución mínima si es necesario
"""

import os
import sys
import hashlib
import shutil
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH) as f:
    CFG = yaml.safe_load(f)

CATEGORIES   = list(CFG["dataset"]["categories"].keys())
RAW_DIR      = ROOT / CFG["dataset"]["raw_dir"]
STATS_DIR    = ROOT / CFG["dataset"]["stats_dir"]
EXTENSIONS   = tuple(CFG["dataset"]["extensions"])
MIN_SIZE     = 64    # px mínimo lado corto
TARGET_MAX   = 1024  # px máximo lado largo (para no guardar imgs enormes)

STATS_DIR.mkdir(parents=True, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def md5(path: Path) -> str:
    """Calcula hash MD5 de un archivo."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> tuple[bool, str]:
    """Verifica que la imagen sea legible y tenga dimensiones mínimas."""
    try:
        img = cv2.imread(str(path))
        if img is None:
            return False, "OpenCV no pudo leer la imagen"
        h, w = img.shape[:2]
        if min(h, w) < MIN_SIZE:
            return False, f"Muy pequeña: {w}x{h} (mínimo {MIN_SIZE}px)"
        return True, "OK"
    except Exception as e:
        return False, str(e)


def resize_if_needed(path: Path) -> bool:
    """Redimensiona si el lado más largo excede TARGET_MAX. Retorna True si se modificó."""
    img = cv2.imread(str(path))
    if img is None:
        return False
    h, w = img.shape[:2]
    max_side = max(h, w)
    if max_side <= TARGET_MAX:
        return False
    scale = TARGET_MAX / max_side
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def rename_images(category_dir: Path, category_name: str) -> list[Path]:
    """Renombra imágenes a formato: {categoria}_{index:05d}.jpg"""
    files = sorted([
        p for p in category_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS and p.is_file()
    ])
    renamed = []
    for i, src in enumerate(files):
        dst = category_dir / f"{category_name}_{i:05d}.jpg"
        if src != dst:
            # Convertir a JPEG si no lo es
            if src.suffix.lower() != ".jpg":
                img = cv2.imread(str(src))
                if img is not None:
                    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    src.unlink()
            else:
                src.rename(dst)
        renamed.append(dst if dst.exists() else src)
    return renamed


# ── Análisis de imágenes ──────────────────────────────────────────────────────

def analyze_category(category: str) -> dict:
    """Analiza todas las imágenes de una categoría."""
    cat_dir = RAW_DIR / category
    if not cat_dir.exists():
        print(f"  ⚠️  Directorio no encontrado: {cat_dir}")
        return {}

    files = sorted([
        p for p in cat_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS and p.is_file()
    ])

    stats = {
        "category": category,
        "total_found": len(files),
        "valid": 0,
        "invalid": [],
        "duplicates_removed": 0,
        "resized": 0,
        "widths": [],
        "heights": [],
        "file_sizes_kb": [],
        "hashes": {}
    }

    print(f"\n  📂 {category.upper()} — {len(files)} archivos encontrados")

    valid_files = []
    for path in tqdm(files, desc=f"    Validando", unit="img"):
        ok, reason = is_valid_image(path)
        if not ok:
            stats["invalid"].append({"file": path.name, "reason": reason})
            path.unlink()
            continue

        # Deduplicación
        h = md5(path)
        if h in stats["hashes"]:
            stats["duplicates_removed"] += 1
            path.unlink()
            continue
        stats["hashes"][h] = path.name
        valid_files.append(path)

    # Redimensionar y recolectar stats
    for path in tqdm(valid_files, desc=f"    Procesando", unit="img"):
        if resize_if_needed(path):
            stats["resized"] += 1

        img = cv2.imread(str(path))
        if img is not None:
            h, w = img.shape[:2]
            stats["widths"].append(w)
            stats["heights"].append(h)
            stats["file_sizes_kb"].append(path.stat().st_size / 1024)

    stats["valid"] = len(valid_files)
    del stats["hashes"]  # No serializable en JSON limpio

    # Renombrar
    print(f"    🔤 Renombrando a formato estándar...")
    rename_images(RAW_DIR / category, category)

    # Resumen
    if stats["widths"]:
        stats["avg_width"]  = round(float(np.mean(stats["widths"])), 1)
        stats["avg_height"] = round(float(np.mean(stats["heights"])), 1)
        stats["avg_size_kb"] = round(float(np.mean(stats["file_sizes_kb"])), 1)
        stats["min_width"]  = min(stats["widths"])
        stats["min_height"] = min(stats["heights"])
        stats["max_width"]  = max(stats["widths"])
        stats["max_height"] = max(stats["heights"])

    print(f"    ✅ Válidas: {stats['valid']}")
    print(f"    ❌ Inválidas eliminadas: {len(stats['invalid'])}")
    print(f"    🔁 Duplicados eliminados: {stats['duplicates_removed']}")
    print(f"    📐 Redimensionadas: {stats['resized']}")
    if stats["widths"]:
        print(f"    📏 Resolución promedio: {stats['avg_width']}x{stats['avg_height']} px")

    return stats


# ── Visualizaciones ───────────────────────────────────────────────────────────

def plot_dataset_distribution(all_stats: list[dict]):
    """Gráfica de distribución de clases."""
    categories = [s["category"] for s in all_stats]
    counts     = [s["valid"] for s in all_stats]
    colors     = ["#2d6a4f", "#f4a261", "#343a40"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SmartBin AI — Dataset Raw Analysis", fontsize=14, fontweight="bold")

    # Barras
    bars = axes[0].bar(categories, counts, color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Imágenes por Categoría")
    axes[0].set_ylabel("Número de imágenes")
    axes[0].set_ylim(0, max(counts) * 1.2)
    for bar, count in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     str(count), ha="center", va="bottom", fontweight="bold")

    # Pie
    axes[1].pie(counts, labels=categories, colors=colors, autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 11})
    axes[1].set_title("Distribución Porcentual")

    plt.tight_layout()
    out = STATS_DIR / "dataset_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Gráfica guardada: {out}")


def plot_resolution_distribution(all_stats: list[dict]):
    """Distribución de resoluciones por categoría."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Distribución de Resoluciones", fontsize=13, fontweight="bold")

    colors = ["#2d6a4f", "#f4a261", "#343a40"]
    for ax, stats, color in zip(axes, all_stats, colors):
        if stats.get("widths"):
            ax.scatter(stats["widths"], stats["heights"],
                       alpha=0.4, color=color, s=10)
            ax.set_title(stats["category"].capitalize())
            ax.set_xlabel("Ancho (px)")
            ax.set_ylabel("Alto (px)")
            ax.axvline(224, color="red", linestyle="--", linewidth=0.8, label="224px")
            ax.axhline(224, color="red", linestyle="--", linewidth=0.8)
            ax.legend(fontsize=8)

    plt.tight_layout()
    out = STATS_DIR / "resolution_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Gráfica resoluciones guardada: {out}")


def generate_sample_grid(n_samples: int = 5):
    """Genera un grid con muestras de cada categoría."""
    fig, axes = plt.subplots(3, n_samples, figsize=(n_samples * 3, 10))
    fig.suptitle("Muestras del Dataset por Categoría", fontsize=13, fontweight="bold")

    cat_labels = {
        "organico":     "🟢 Orgánico",
        "reciclable":   "🟡 Reciclable",
        "no_reciclable": "⚫ No Reciclable"
    }

    for row, cat in enumerate(CATEGORIES):
        cat_dir = RAW_DIR / cat
        files = sorted(cat_dir.glob("*.jpg"))[:n_samples]
        for col in range(n_samples):
            ax = axes[row][col]
            ax.axis("off")
            if col < len(files):
                img = cv2.imread(str(files[col]))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img_rgb = cv2.resize(img_rgb, (200, 200))
                    ax.imshow(img_rgb)
                    if col == 0:
                        ax.set_ylabel(cat_labels.get(cat, cat),
                                      fontsize=11, fontweight="bold", labelpad=10)
                        ax.yaxis.set_visible(True)
                        ax.set_yticks([])

    plt.tight_layout()
    out = STATS_DIR / "sample_grid.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Grid de muestras guardado: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SmartBin AI — Organización del Dataset Raw")
    print("=" * 60)
    print(f"\n  Directorio raíz: {RAW_DIR}")
    print(f"  Categorías: {CATEGORIES}")
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_stats = []
    for category in CATEGORIES:
        stats = analyze_category(category)
        if stats:
            all_stats.append(stats)

    if not all_stats:
        print("\n❌ No se encontraron imágenes. Asegúrate de colocar tus imágenes en:")
        for cat in CATEGORIES:
            print(f"   dataset/raw/{cat}/")
        sys.exit(1)

    # Resumen global
    total_valid = sum(s["valid"] for s in all_stats)
    print("\n" + "=" * 60)
    print("  RESUMEN GLOBAL")
    print("=" * 60)
    print(f"  Total imágenes válidas: {total_valid}")
    for s in all_stats:
        print(f"  • {s['category']:15s}: {s['valid']:4d} imágenes")

    # Advertencia de desbalance
    counts = [s["valid"] for s in all_stats]
    if max(counts) / (min(counts) + 1) > 2.0:
        print("\n  ⚠️  DESBALANCE DETECTADO — La augmentación compensará esto.")

    # Guardar stats en JSON
    stats_path = STATS_DIR / "raw_dataset_stats.json"
    # Limpiar listas grandes para JSON
    stats_export = []
    for s in all_stats:
        se = {k: v for k, v in s.items()
              if k not in ("widths", "heights", "file_sizes_kb")}
        stats_export.append(se)

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_valid": total_valid,
            "categories": stats_export
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Stats guardadas: {stats_path}")

    # Visualizaciones
    print("\n  Generando visualizaciones...")
    try:
        plot_dataset_distribution(all_stats)
        plot_resolution_distribution(all_stats)
        generate_sample_grid()
    except Exception as e:
        print(f"  ⚠️  Error en visualización: {e}")

    print("\n" + "=" * 60)
    print("  ✅ FASE 1A COMPLETADA — Dataset organizado")
    print("  ➡️  Siguiente: python labeling/02_split_dataset.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
