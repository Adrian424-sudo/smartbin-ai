"""
SmartBin AI — Fase 2C: Segmentación con SAM2
=============================================
Modelo : SAM2 Hiera Tiny (Meta AI, 2024)
Tarea  : Instance Segmentation — máscara pixel a pixel del objeto
Entorno: Google Colab + GPU T4

SAM2 es un modelo "promptable": recibe puntos o bboxes como prompt
y genera la máscara del objeto. Lo usamos con el bbox predicho
por el detector como prompt → segmentación automática.

Uso en Colab:
  %%writefile training/train_segmentor.py
  !python training/train_segmentor.py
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
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

# ── Detectar entorno ──────────────────────────────────────────────────────────
IN_COLAB = "google.colab" in sys.modules
ROOT = Path("/content/smartbin-ai") if IN_COLAB else Path(__file__).resolve().parent.parent

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

CATEGORIES  = ["organico", "reciclable", "no_reciclable"]
PROC_DIR    = ROOT / "dataset" / "processed"
AUG_DIR     = ROOT / "dataset" / "augmented"
RESULT_DIR  = ROOT / "training" / "results" / "segmentor"
CKPT_PATH   = ROOT / "training" / "checkpoints" / "segmentor_best.pth"
SAM2_WEIGHTS = ROOT / "training" / "checkpoints" / "sam2_hiera_tiny.pt"
SAM2_REPO   = ROOT / "sam2_repo"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Hiperparámetros
EPOCHS      = 20
BATCH_SIZE  = 4 if DEVICE.type == "cpu" else 8
LR          = 1e-5
IMG_SIZE    = 1024   # SAM2 espera 1024x1024
PATIENCE    = 6

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════════════════════════════════════
#  VERIFICAR SAM2
# ══════════════════════════════════════════════════════════════════════════════

def check_sam2_available() -> bool:
    """Verifica si SAM2 está instalado y los pesos disponibles."""
    try:
        sys.path.insert(0, str(SAM2_REPO))
        import sam2
        print("  ✅ SAM2 importado correctamente")
    except ImportError:
        print("  ⚠️  SAM2 no encontrado. Instalando...")
        os.system(f"pip install -e {SAM2_REPO} -q")
        try:
            import sam2
            print("  ✅ SAM2 instalado y disponible")
        except:
            print("  ❌ No se pudo instalar SAM2")
            return False

    if not SAM2_WEIGHTS.exists():
        print(f"  ⚠️  Pesos SAM2 no encontrados en {SAM2_WEIGHTS}")
        print(f"  ⬇️  Descargando pesos SAM2 Tiny...")
        os.system(
            f'curl -L "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt" '
            f'-o "{SAM2_WEIGHTS}" --progress-bar'
        )
        if SAM2_WEIGHTS.exists():
            print(f"  ✅ Pesos descargados ({SAM2_WEIGHTS.stat().st_size/1024/1024:.1f} MB)")
        else:
            return False

    return True


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET — Genera máscaras sintéticas si no hay anotaciones
# ══════════════════════════════════════════════════════════════════════════════

class SegmentationDataset(Dataset):
    """
    Dataset para segmentación.

    Si no tienes máscaras ground truth:
      → Genera máscaras sintéticas (elipse central + variación aleatoria)
        que simulan un objeto de basura en el centro del frame.

    Si TIENES máscaras PNG (blanco=objeto, negro=fondo):
      → Colocarlas en dataset/masks/{categoria}/{nombre_imagen}.png
    """

    CAT2ID = {"organico": 0, "reciclable": 1, "no_reciclable": 2}

    def __init__(self, img_dir: Path, split: str = "train"):
        self.split   = split
        self.samples = []   # [(img_path, class_id, mask_path_or_None)]

        masks_dir = ROOT / "dataset" / "masks"

        for cat in CATEGORIES:
            cat_dir = img_dir / cat if (img_dir / cat).exists() else img_dir
            if not cat_dir.exists():
                continue
            for img_path in cat_dir.glob("*.jpg"):
                mask_path = masks_dir / cat / (img_path.stem + ".png")
                self.samples.append((
                    img_path,
                    self.CAT2ID[cat],
                    mask_path if mask_path.exists() else None
                ))

        self.img_transform = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
        print(f"  [{split}] Segmentation dataset: {len(self.samples)} imágenes")

    def _generate_synthetic_mask(self, W: int, H: int) -> np.ndarray:
        """
        Genera una máscara elíptica sintética que simula un objeto de basura
        en el centro del frame. Añade perturbación aleatoria.
        """
        mask = np.zeros((H, W), dtype=np.uint8)
        cx, cy = W // 2, H // 2

        # Elipse central con variación aleatoria
        rx = int(W * np.random.uniform(0.25, 0.45))
        ry = int(H * np.random.uniform(0.25, 0.45))
        offset_x = int(W * np.random.uniform(-0.1, 0.1))
        offset_y = int(H * np.random.uniform(-0.1, 0.1))

        y_grid, x_grid = np.ogrid[:H, :W]
        ellipse = ((x_grid - (cx + offset_x))**2 / rx**2 +
                   (y_grid - (cy + offset_y))**2 / ry**2) <= 1
        mask[ellipse] = 1

        # Agregar pequeñas perturbaciones
        noise = np.random.rand(H, W) < 0.02
        mask = np.clip(mask.astype(int) + noise.astype(int), 0, 1).astype(np.uint8)

        return mask

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_id, mask_path = self.samples[idx]

        # Imagen
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        img_t = self.img_transform(img)

        # Máscara
        if mask_path is not None:
            mask = Image.open(mask_path).convert("L")
            mask = mask.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
            mask_arr = (np.array(mask) > 127).astype(np.float32)
        else:
            mask_arr = self._generate_synthetic_mask(IMG_SIZE, IMG_SIZE).astype(np.float32)

        # Punto central como prompt para SAM2
        mask_indices = np.argwhere(mask_arr > 0)
        if len(mask_indices) > 0:
            center = mask_indices.mean(axis=0)
            prompt_point = torch.tensor([center[1], center[0]], dtype=torch.float32)  # x, y
        else:
            prompt_point = torch.tensor([IMG_SIZE/2, IMG_SIZE/2], dtype=torch.float32)

        mask_t = torch.from_numpy(mask_arr).unsqueeze(0)  # [1, H, W]

        return img_t, mask_t, torch.tensor(class_id), prompt_point


# ══════════════════════════════════════════════════════════════════════════════
#  MODELO SAM2 FINE-TUNABLE
# ══════════════════════════════════════════════════════════════════════════════

class SAM2Segmentor(nn.Module):
    """
    Wrapper de SAM2 para fine-tuning.
    Congela el image encoder (muy costoso) y fine-tunea
    solo el mask decoder con nuestros datos.
    """

    def __init__(self):
        super().__init__()
        self._sam2_loaded = False
        self._load_sam2()

    def _load_sam2(self):
        try:
            sys.path.insert(0, str(SAM2_REPO))
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            # Configuración SAM2 Tiny
            sam2_cfg = "sam2_hiera_t.yaml"
            self.sam2 = build_sam2(sam2_cfg, str(SAM2_WEIGHTS), device=DEVICE)

            # Congelar image encoder (muy costoso en CPU/GPU)
            for param in self.sam2.image_encoder.parameters():
                param.requires_grad = False

            # Fine-tunear solo el mask decoder y prompt encoder
            for param in self.sam2.mask_decoder.parameters():
                param.requires_grad = True
            for param in self.sam2.prompt_encoder.parameters():
                param.requires_grad = True

            self.predictor = SAM2ImagePredictor(self.sam2)
            self._sam2_loaded = True

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total     = sum(p.numel() for p in self.parameters())
            print(f"  ✅ SAM2 cargado: {trainable:,} / {total:,} parámetros entrenables")

        except Exception as e:
            print(f"  ⚠️  Error cargando SAM2: {e}")
            print(f"  → Usando segmentador de respaldo (UNet ligero)")
            self._sam2_loaded = False
            self._build_fallback()

    def _build_fallback(self):
        """UNet ligero como fallback si SAM2 no está disponible."""
        from torch import nn
        self.encoder = nn.Sequential(
            nn.Conv2d(3,  32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 2, stride=2),  nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 2, stride=2),
        )

    def forward_fallback(self, imgs):
        """Forward del fallback UNet."""
        x = self.encoder(imgs)
        x = self.decoder(x)
        # Resize al tamaño objetivo
        x = nn.functional.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        return torch.sigmoid(x)

    def forward(self, imgs, prompt_points=None):
        """
        imgs: [B, 3, H, W]
        prompt_points: [B, 2] (x, y) normalizados
        """
        if not self._sam2_loaded:
            return self.forward_fallback(imgs)

        # SAM2 procesa imagen a imagen en modo fine-tuning
        masks_batch = []
        for i in range(imgs.shape[0]):
            img_np = imgs[i].detach().cpu().permute(1,2,0).numpy()
            # Desnormalizar
            img_np = img_np * np.array(STD) + np.array(MEAN)
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)

            self.predictor.set_image(img_np)

            if prompt_points is not None:
                pt = prompt_points[i].cpu().numpy()
                point_coords  = np.array([[pt[0], pt[1]]])
                point_labels  = np.array([1])   # 1 = foreground
                masks, scores, _ = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=False
                )
                mask_pred = torch.from_numpy(masks[0]).float().unsqueeze(0).to(DEVICE)
            else:
                mask_pred = torch.zeros(1, IMG_SIZE, IMG_SIZE).to(DEVICE)

            masks_batch.append(mask_pred)

        return torch.stack(masks_batch)  # [B, 1, H, W]


# ══════════════════════════════════════════════════════════════════════════════
#  LOSS DE SEGMENTACIÓN
# ══════════════════════════════════════════════════════════════════════════════

class SegmentationLoss(nn.Module):
    """
    Combinación de Binary Cross Entropy + Dice Loss.
    Optimal para segmentación binaria.
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight
        self.bce         = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred, target, smooth=1.0):
        pred_sig  = torch.sigmoid(pred)
        inter     = (pred_sig * target).sum(dim=(2, 3))
        dice      = (2 * inter + smooth) / (pred_sig.sum(dim=(2,3)) + target.sum(dim=(2,3)) + smooth)
        return (1 - dice).mean()

    def forward(self, pred, target):
        bce  = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        return self.bce_weight * bce + self.dice_weight * dice


def compute_dice(pred_mask: torch.Tensor, target_mask: torch.Tensor, threshold: float = 0.5) -> float:
    """Calcula Dice Score (métrica principal para segmentación)."""
    pred_bin = (torch.sigmoid(pred_mask) > threshold).float()
    inter    = (pred_bin * target_mask).sum().item()
    union    = pred_bin.sum().item() + target_mask.sum().item()
    return (2 * inter + 1e-6) / (union + 1e-6)


def compute_iou_seg(pred_mask, target_mask, threshold=0.5):
    """IoU para segmentación."""
    pred_bin = (torch.sigmoid(pred_mask) > threshold).float()
    inter    = (pred_bin * target_mask).sum().item()
    union    = (pred_bin + target_mask).clamp(0, 1).sum().item()
    return (inter + 1e-6) / (union + 1e-6)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN / EVAL
# ══════════════════════════════════════════════════════════════════════════════

def train_seg_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    total_loss = dice_sum = 0.0
    total = 0

    pbar = tqdm(loader, desc=f"  Epoch {epoch:03d} [Train]", leave=False,
                bar_format="{l_bar}{bar:28}{r_bar}")

    for imgs, masks, _, prompt_pts in pbar:
        imgs      = imgs.to(DEVICE, non_blocking=True)
        masks     = masks.to(DEVICE, non_blocking=True)
        prompt_pts = prompt_pts.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        if model._sam2_loaded:
            # SAM2: inferencia sin gradient (congelado encoder)
            # Solo el decoder tiene grad
            with autocast(enabled=USE_AMP):
                pred_masks = model(imgs, prompt_pts)
                loss = criterion(pred_masks, masks)
        else:
            with autocast(enabled=USE_AMP):
                pred_masks = model.forward_fallback(imgs)
                loss = criterion(pred_masks, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        scaler.step(optimizer)
        scaler.update()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        dice_sum   += compute_dice(pred_masks.detach(), masks.detach()) * bs
        total      += bs

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "dice": f"{dice_sum/total:.3f}"})

    return total_loss / total, dice_sum / total


@torch.no_grad()
def eval_seg_epoch(model, loader, criterion, split="Val"):
    model.eval()
    total_loss = dice_sum = iou_sum = 0.0
    total = 0

    for imgs, masks, _, prompt_pts in loader:
        imgs      = imgs.to(DEVICE, non_blocking=True)
        masks     = masks.to(DEVICE, non_blocking=True)
        prompt_pts = prompt_pts.to(DEVICE)

        if model._sam2_loaded:
            pred_masks = model(imgs, prompt_pts)
        else:
            pred_masks = model.forward_fallback(imgs)

        loss = criterion(pred_masks, masks)
        bs   = imgs.size(0)
        total_loss += loss.item() * bs
        dice_sum   += compute_dice(pred_masks, masks) * bs
        iou_sum    += compute_iou_seg(pred_masks, masks) * bs
        total      += bs

    return total_loss/total, dice_sum/total, iou_sum/total


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def plot_segmentation_examples(model, loader, class_names, save_dir, n=6):
    """Visualiza ejemplos de segmentación: imagen | GT mask | pred mask | overlay."""
    model.eval()
    inv_mean = torch.tensor([-m/s for m, s in zip(MEAN, STD)])
    inv_std  = torch.tensor([1/s for s in STD])
    inv_norm = T.Normalize(mean=inv_mean, std=inv_std)

    examples = []
    with torch.no_grad():
        for imgs, masks, cls_ids, prompt_pts in loader:
            pred_m = model(imgs.to(DEVICE), prompt_pts.to(DEVICE))
            for i in range(len(imgs)):
                examples.append((imgs[i], masks[i], pred_m[i].cpu(), cls_ids[i].item()))
                if len(examples) >= n:
                    break
            if len(examples) >= n:
                break

    fig, axes = plt.subplots(n, 4, figsize=(16, n * 3.5))
    fig.suptitle("Segmentación SAM2 — Original | GT Mask | Pred Mask | Overlay", fontsize=12)

    for row, (img_t, gt_mask, pred_mask, cls_id) in enumerate(examples):
        img_vis = inv_norm(img_t).clamp(0, 1).permute(1, 2, 0).numpy()
        gt_np   = gt_mask.squeeze().numpy()
        pred_np = (torch.sigmoid(pred_mask.squeeze()) > 0.5).float().numpy()

        dice = compute_dice(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0))

        # Original
        axes[row][0].imshow(img_vis)
        axes[row][0].set_title(f"Original\n{class_names[cls_id]}", fontsize=8)

        # GT
        axes[row][1].imshow(gt_np, cmap="Greens", vmin=0, vmax=1)
        axes[row][1].set_title("GT Mask", fontsize=8)

        # Predicción
        axes[row][2].imshow(pred_np, cmap="Blues", vmin=0, vmax=1)
        axes[row][2].set_title(f"Pred Mask\nDice={dice:.3f}", fontsize=8)

        # Overlay
        overlay = img_vis.copy()
        overlay[pred_np > 0] = overlay[pred_np > 0] * 0.5 + np.array([0, 0.5, 1.0]) * 0.5
        axes[row][3].imshow(np.clip(overlay, 0, 1))
        axes[row][3].set_title("Overlay", fontsize=8)

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    out = save_dir / "segmentation_examples.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  📊 Ejemplos segmentación guardados: {out}")


def plot_seg_curves(history, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("SmartBin AI — Curvas de Segmentación (SAM2)", fontsize=12)
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "b-", label="Train")
    axes[0].plot(epochs, history["val_loss"],   "r-", label="Val")
    axes[0].set_title("Loss (BCE + Dice)"); axes[0].legend()

    axes[1].plot(epochs, history["train_dice"], "b-", label="Train Dice")
    axes[1].plot(epochs, history["val_dice"],   "r-", label="Val Dice")
    axes[1].axhline(0.85, color="orange", linestyle="--")
    axes[1].set_title("Dice Score"); axes[1].set_ylim(0, 1.05); axes[1].legend()

    axes[2].plot(epochs, history["val_iou"], "g-", label="Val IoU")
    axes[2].axhline(0.5, color="orange", linestyle="--", label="IoU=0.5")
    axes[2].set_title("IoU Score"); axes[2].set_ylim(0, 1.05); axes[2].legend()

    for ax in axes: ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = save_dir / "segmentor_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Curvas segmentación guardadas: {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def train():
    print("=" * 65)
    print("  SmartBin AI — Entrenamiento del Segmentador")
    print("  Modelo: SAM2 Hiera Tiny (Meta AI 2024)")
    print("=" * 65)
    print(f"\n  Dispositivo: {DEVICE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE}")

    # Verificar SAM2
    sam2_ok = check_sam2_available()
    if not sam2_ok:
        print("  ⚠️  Continuando con segmentador fallback (UNet ligero)")

    # Datasets
    train_dir = AUG_DIR if AUG_DIR.exists() else PROC_DIR / "train"
    train_ds  = SegmentationDataset(train_dir,        "train")
    val_ds    = SegmentationDataset(PROC_DIR / "val",  "val")
    test_ds   = SegmentationDataset(PROC_DIR / "test", "test")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=USE_AMP)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Modelo
    model     = SAM2Segmentor().to(DEVICE)
    criterion = SegmentationLoss(bce_weight=0.4, dice_weight=0.6)

    # Solo optimizar parámetros entrenables
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR*0.01)
    scaler    = GradScaler(enabled=USE_AMP)

    history = {
        "train_loss": [], "train_dice": [],
        "val_loss":   [], "val_dice":   [], "val_iou": [],
        "best_epoch": 0,  "best_dice": 0.0
    }
    best_weights = copy.deepcopy({k: v.clone() for k, v in model.state_dict().items()
                                  if isinstance(v, torch.Tensor)})
    patience_ctr = 0
    start = time.time()

    print(f"\n{'─'*55}")
    print(f"  {'Ep':>4} │ {'T-Loss':>8} │ {'T-Dice':>7} │ {'V-Dice':>7} │ {'V-IoU':>7} │")
    print(f"{'─'*55}")

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_dice = train_seg_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
        v_loss, v_dice, v_iou = eval_seg_epoch(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["train_dice"].append(t_dice)
        history["val_loss"].append(v_loss)
        history["val_dice"].append(v_dice)
        history["val_iou"].append(v_iou)

        is_best = v_dice > history["best_dice"] + 0.001
        marker  = " ⭐" if is_best else ""
        print(f"  {epoch:>4} │ {t_loss:>8.4f} │ {t_dice:>7.4f} │ {v_dice:>7.4f} │ {v_iou:>7.4f} │{marker}")

        if is_best:
            history["best_dice"]  = v_dice
            history["best_epoch"] = epoch
            patience_ctr = 0
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_dice": v_dice, "val_iou": v_iou,
                "sam2_loaded": model._sam2_loaded
            }, str(CKPT_PATH))
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n  ⏹  Early stopping en epoch {epoch}")
                break

    elapsed = time.time() - start
    print(f"\n  ⏱  Tiempo: {elapsed/60:.1f} min")
    print(f"  🏆 Mejor Val Dice: {history['best_dice']:.4f} (epoch {history['best_epoch']})")

    # Evaluar en test
    ckpt = torch.load(str(CKPT_PATH), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])

    _, test_dice, test_iou = eval_seg_epoch(model, test_loader, criterion, "Test")

    print(f"\n{'─'*55}")
    print("  RESULTADOS FINALES — TEST SET")
    print(f"{'─'*55}")
    print(f"  Dice Score : {test_dice:.4f}")
    print(f"  IoU Score  : {test_iou:.4f}")

    # Visualizaciones
    plot_seg_curves(history, RESULT_DIR)
    plot_segmentation_examples(model, test_loader, CATEGORIES, RESULT_DIR)

    # Guardar métricas
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": "sam2_hiera_tiny",
        "device": str(DEVICE),
        "sam2_available": model._sam2_loaded,
        "test_dice": test_dice,
        "test_iou": test_iou,
        "best_epoch": history["best_epoch"],
        "elapsed_minutes": round(elapsed/60, 2),
    }
    with open(RESULT_DIR / "segmentor_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  ✅ SEGMENTADOR ENTRENADO")
    print(f"  Dice: {test_dice:.4f} | IoU: {test_iou:.4f}")
    print(f"  ➡️  Siguiente: python training/evaluate.py")
    print(f"{'='*65}")

    return model, test_dice, test_iou


if __name__ == "__main__":
    train()
