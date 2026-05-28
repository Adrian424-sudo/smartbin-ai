"""
SmartBin AI — Fase 1C: Augmentación del Dataset
================================================
Expande el dataset de entrenamiento de ~500 a ~2000 imágenes
por clase usando técnicas de augmentación realistas para
condiciones de cámara de contenedor.

Ejecutar después de 02_split_dataset.py:
  python labeling/03_augment_dataset.py

NOTA: Solo se augmenta el set de ENTRENAMIENTO.
      Val y Test permanecen intactos (imágenes originales).
"""

import sys
import json
import random
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import yaml
import albumentations as A
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH) as f:
    CFG = yaml.safe_load(f)

CATEGORIES    = list(CFG["dataset"]["categories"].keys())
PROCESSED_DIR = ROOT / CFG["dataset"]["processed_dir"]
AUGMENTED_DIR = ROOT / CFG["dataset"]["augmented_dir"]
STATS_DIR     = ROOT / CFG["dataset"]["stats_dir"]

TARGET_PER_CLASS = CFG["augmentation"]["target_per_class"]
AUG_CFG          = CFG["augmentation"]["techniques"]
SEED             = CFG["dataset"]["split"]["seed"]

random.seed(SEED)
np.random.seed(SEED)


# ── Pipeline de Augmentación ──────────────────────────────────────────────────

def build_augmentation_pipeline(severity: str = "medium") -> A.Compose:
    """
    Construye pipeline Albumentations adaptado para imágenes de basura
    en condición de cámara fija (webcam de contenedor).

    severity: 'light' | 'medium' | 'heavy'
    """
    # Transforms base (siempre aplicados)
    base = [
        A.Resize(256, 256, always_apply=True),
    ]

    # Transforms geométricas
    geometric = [
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=30, p=0.6, border_mode=cv2.BORDER_REFLECT_101),
        A.RandomResizedCrop(
            size=(224, 224),
            scale=(0.7, 1.0),
            ratio=(0.8, 1.2),
            p=0.7
        ),
        A.Perspective(scale=(0.05, 0.1), p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.15,
            rotate_limit=20,
            p=0.4
        ),
    ]

    # Transforms de color/iluminación (simula variaciones de luz en la escuela)
    color = [
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.7
        ),
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.5
        ),
        A.RGBShift(
            r_shift_limit=15,
            g_shift_limit=15,
            b_shift_limit=15,
            p=0.4
        ),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.3),
        A.ToGray(p=0.05),  # Simula cámara en blanco/negro o baja saturación
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.4
        ),
    ]

    # Noise y blur (simula condiciones de cámara)
    noise_blur = [
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.MotionBlur(blur_limit=7, p=0.2),
        A.GaussNoise(std_range=(0.05, 0.15), p=0.3),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.2),
        A.ImageCompression(quality_range=(60, 95), p=0.2),
    ]

    # Oclusión (simula basura parcialmente visible)
    occlusion = [
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(10, 40),
            hole_width_range=(10, 40),
            fill=0,
            p=0.3
        ),
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            p=0.3
        ),
    ]

    if severity == "light":
        transforms = base + geometric[:2] + color[:2]
    elif severity == "heavy":
        transforms = base + geometric + color + noise_blur + occlusion
    else:  # medium
        transforms = base + geometric[:4] + color[:4] + noise_blur[:3] + occlusion[:2]

    transforms.append(A.Resize(224, 224, always_apply=True))

    return A.Compose(transforms)


# ── Funciones de augmentación ─────────────────────────────────────────────────

def load_image(path: Path) -> np.ndarray | None:
    """Carga imagen BGR → RGB."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(img_rgb: np.ndarray, path: Path):
    """Guarda imagen RGB como JPEG."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def augment_category(category: str) -> dict:
    """Augmenta todas las imágenes de entrenamiento de una categoría."""
    src_dir = PROCESSED_DIR / "train" / category
    dst_dir = AUGMENTED_DIR / category
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Limpiar augmentación previa
    for f in dst_dir.glob("*.jpg"):
        f.unlink()

    source_files = sorted(src_dir.glob("*.jpg"))
    n_source = len(source_files)

    if n_source == 0:
        print(f"  ⚠️  Sin imágenes en {src_dir}")
        return {"source": 0, "generated": 0, "total": 0}

    print(f"\n  📂 {category.upper()}")
    print(f"     Fuente: {n_source} imágenes")
    print(f"     Objetivo: {TARGET_PER_CLASS} imágenes")

    # Copiar originales primero
    copied = 0
    for src in source_files:
        dst = dst_dir / f"orig_{src.name}"
        import shutil
        shutil.copy2(src, dst)
        copied += 1

    # Calcular cuántas augmentaciones necesitamos
    n_to_generate = max(0, TARGET_PER_CLASS - n_source)
    augmentations_per_image = max(1, (n_to_generate // n_source) + 1)

    print(f"     Augmentaciones por imagen: ~{augmentations_per_image}")

    pipeline_medium = build_augmentation_pipeline("medium")
    pipeline_heavy  = build_augmentation_pipeline("heavy")
    pipeline_light  = build_augmentation_pipeline("light")

    generated = 0
    aug_idx = 0

    pbar = tqdm(total=n_to_generate, desc=f"     Generando", unit="img")

    while generated < n_to_generate:
        for src_path in source_files:
            if generated >= n_to_generate:
                break

            img = load_image(src_path)
            if img is None:
                continue

            # Alternar pipelines para variedad
            pipeline = random.choice([pipeline_light, pipeline_medium, pipeline_heavy])

            try:
                result = pipeline(image=img)
                aug_img = result["image"]
                out_name = f"aug_{category}_{aug_idx:06d}.jpg"
                save_image(aug_img, dst_dir / out_name)
                generated += 1
                aug_idx += 1
                pbar.update(1)
            except Exception as e:
                continue  # Skip failed augmentations

    pbar.close()

    total = len(list(dst_dir.glob("*.jpg")))
    print(f"     ✅ Total final: {total} imágenes ({n_source} originales + {generated} augmentadas)")

    return {
        "source": n_source,
        "copied_originals": copied,
        "generated": generated,
        "total": total
    }


# ── Visualización de augmentaciones ──────────────────────────────────────────

def visualize_augmentations(category: str, n_examples: int = 8):
    """Muestra ejemplos de augmentación para una categoría."""
    src_dir = PROCESSED_DIR / "train" / category
    files = list(src_dir.glob("*.jpg"))
    if not files:
        return

    src_path = random.choice(files)
    img = load_image(src_path)
    if img is None:
        return

    pipeline = build_augmentation_pipeline("medium")

    fig, axes = plt.subplots(2, n_examples // 2 + 1, figsize=(16, 6))
    fig.suptitle(f"Ejemplos de Augmentación — {category.capitalize()}", fontsize=12)
    axes = axes.flatten()

    # Original
    orig_resized = cv2.resize(img, (224, 224))
    axes[0].imshow(orig_resized)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")

    # Augmentadas
    for i in range(1, len(axes)):
        try:
            result = pipeline(image=img)
            axes[i].imshow(result["image"])
            axes[i].set_title(f"Aug #{i}", fontsize=9)
        except:
            pass
        axes[i].axis("off")

    plt.tight_layout()
    out = STATS_DIR / f"augmentation_examples_{category}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊 Ejemplos augmentación guardados: {out}")


def plot_augmentation_summary(results: dict):
    """Gráfica resumen de augmentación."""
    cats = list(results.keys())
    sources  = [results[c]["source"] for c in cats]
    totals   = [results[c]["total"]  for c in cats]
    targets  = [TARGET_PER_CLASS] * len(cats)

    x = np.arange(len(cats))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, sources,  width, label="Originales",     color="#4a90d9")
    ax.bar(x,         totals,   width, label="Post-aug total", color="#2d6a4f")
    ax.bar(x + width, targets,  width, label="Objetivo",       color="#f4a261", alpha=0.6, linestyle="--")

    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats])
    ax.set_title("SmartBin AI — Resultado de Augmentación", fontsize=12)
    ax.set_ylabel("Número de imágenes")
    ax.legend()
    ax.axhline(TARGET_PER_CLASS, color="red", linestyle="--",
               linewidth=0.8, label=f"Target ({TARGET_PER_CLASS})")

    plt.tight_layout()
    out = STATS_DIR / "augmentation_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Resumen de augmentación guardado: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SmartBin AI — Augmentación del Dataset")
    print("=" * 60)
    print(f"\n  Objetivo por clase: {TARGET_PER_CLASS} imágenes")
    print(f"  Directorio destino: {AUGMENTED_DIR}")
    print(f"  Seed: {SEED}")

    # Limpiar augmented previo
    if AUGMENTED_DIR.exists():
        print(f"\n  🧹 Limpiando augmentación anterior...")
        shutil.rmtree(AUGMENTED_DIR)
    AUGMENTED_DIR.mkdir(parents=True)

    results = {}
    for category in CATEGORIES:
        result = augment_category(category)
        results[category] = result

        # Visualizar ejemplos
        try:
            visualize_augmentations(category)
        except Exception as e:
            print(f"  ⚠️  No se pudieron generar visualizaciones: {e}")

    # Resumen
    print("\n" + "=" * 60)
    print("  RESUMEN DE AUGMENTACIÓN")
    print("=" * 60)
    print(f"\n  {'Categoría':<18} {'Original':>10} {'Generadas':>10} {'Total':>10}")
    print(f"  {'-'*50}")

    grand_total = 0
    for cat in CATEGORIES:
        if cat in results:
            r = results[cat]
            print(f"  {cat:<18} {r['source']:>10} {r['generated']:>10} {r['total']:>10}")
            grand_total += r["total"]

    print(f"  {'-'*50}")
    print(f"  {'TOTAL':<18} {'':>10} {'':>10} {grand_total:>10}")

    # Guardar reporte
    report = {
        "timestamp": datetime.now().isoformat(),
        "target_per_class": TARGET_PER_CLASS,
        "seed": SEED,
        "results": results,
        "grand_total": grand_total
    }
    report_path = STATS_DIR / "augmentation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Reporte guardado: {report_path}")

    # Visualización
    try:
        plot_augmentation_summary(results)
    except Exception as e:
        print(f"  ⚠️  Error en visualización: {e}")

    print("\n" + "=" * 60)
    print("  ✅ FASE 1C COMPLETADA — Dataset augmentado")
    print(f"  📦 Total imágenes de entrenamiento: {grand_total}")
    print("  ➡️  Siguiente: python labeling/04_dataset_stats.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
