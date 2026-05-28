#!/bin/bash
# ============================================================
#  SmartBin AI — Script de Instalación Completo
#  Ejecutar una sola vez:  bash scripts/setup.sh
# ============================================================

set -e  # Salir si cualquier comando falla

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # Sin color

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo -e "${CYAN}${BOLD}"
echo "╔══════════════════════════════════════════════════════════╗"
echo "║          SmartBin AI — Setup del Entorno                 ║"
echo "║     Contenedor Inteligente de Clasificación de Residuos  ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── Verificar Python ──────────────────────────────────────────
echo -e "${BLUE}[1/8] Verificando Python...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3 no encontrado. Instala Python 3.11+${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo -e "${GREEN}  ✅ Python $PYTHON_VERSION${NC}"

# ── Crear entorno virtual ─────────────────────────────────────
echo -e "\n${BLUE}[2/8] Creando entorno virtual...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}  ✅ Entorno virtual creado en ./venv${NC}"
else
    echo -e "${YELLOW}  ⚠️  Entorno virtual ya existe, saltando...${NC}"
fi

# Activar entorno
source venv/bin/activate
echo -e "${GREEN}  ✅ Entorno activado${NC}"

# ── Actualizar pip ────────────────────────────────────────────
echo -e "\n${BLUE}[3/8] Actualizando pip...${NC}"
pip install --upgrade pip setuptools wheel -q
echo -e "${GREEN}  ✅ pip actualizado${NC}"

# ── Instalar PyTorch (CPU) ────────────────────────────────────
echo -e "\n${BLUE}[4/8] Instalando PyTorch (CPU)...${NC}"
echo -e "${YELLOW}  ℹ️  Versión CPU — Para GPU CUDA ejecuta:${NC}"
echo -e "${YELLOW}     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121${NC}"

pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu -q
echo -e "${GREEN}  ✅ PyTorch CPU instalado${NC}"

# ── Instalar dependencias principales ─────────────────────────
echo -e "\n${BLUE}[5/8] Instalando dependencias del proyecto...${NC}"
pip install \
    opencv-python==4.10.0.84 \
    Pillow==10.4.0 \
    albumentations==1.4.10 \
    timm==1.0.8 \
    effdet==0.4.1 \
    onnx==1.16.1 \
    onnxruntime==1.18.1 \
    scikit-learn==1.5.1 \
    seaborn==0.13.2 \
    matplotlib==3.9.1 \
    tqdm==4.66.4 \
    pyyaml==6.0.1 \
    numpy==1.26.4 \
    pandas==2.2.2 \
    scipy==1.13.1 \
    fastapi==0.111.1 \
    "uvicorn[standard]==0.30.1" \
    python-multipart==0.0.9 \
    websockets==12.0 \
    pydantic==2.8.2 \
    -q
echo -e "${GREEN}  ✅ Dependencias instaladas${NC}"

# ── Instalar SAM2 ─────────────────────────────────────────────
echo -e "\n${BLUE}[6/8] Instalando SAM2 (Segment Anything Model 2)...${NC}"
if [ ! -d "sam2_repo" ]; then
    git clone https://github.com/facebookresearch/sam2.git sam2_repo -q
    cd sam2_repo
    pip install -e . -q
    cd ..
    echo -e "${GREEN}  ✅ SAM2 instalado${NC}"
else
    echo -e "${YELLOW}  ⚠️  SAM2 ya clonado, saltando...${NC}"
fi

# ── Descargar pesos SAM2 ──────────────────────────────────────
echo -e "\n${BLUE}[7/8] Descargando pesos SAM2 Tiny (CPU-friendly)...${NC}"
WEIGHTS_DIR="training/checkpoints"
mkdir -p "$WEIGHTS_DIR"

SAM2_WEIGHTS="$WEIGHTS_DIR/sam2_hiera_tiny.pt"
if [ ! -f "$SAM2_WEIGHTS" ]; then
    echo -e "${YELLOW}  ⬇️  Descargando sam2_hiera_tiny.pt (~38MB)...${NC}"
    curl -L \
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt" \
        -o "$SAM2_WEIGHTS" \
        --progress-bar
    echo -e "${GREEN}  ✅ Pesos SAM2 descargados${NC}"
else
    echo -e "${YELLOW}  ⚠️  Pesos ya existen, saltando...${NC}"
fi

# ── Frontend (Node.js) ────────────────────────────────────────
echo -e "\n${BLUE}[8/8] Configurando Frontend React...${NC}"
if command -v node &> /dev/null; then
    NODE_VERSION=$(node --version)
    echo -e "${GREEN}  ✅ Node.js $NODE_VERSION encontrado${NC}"
    cd frontend
    if [ ! -f "package.json" ]; then
        npm create vite@latest . -- --template react -y -q
    fi
    npm install -q
    cd ..
    echo -e "${GREEN}  ✅ Dependencias frontend instaladas${NC}"
else
    echo -e "${YELLOW}  ⚠️  Node.js no encontrado.${NC}"
    echo -e "${YELLOW}     Instala desde: https://nodejs.org/en/download${NC}"
    echo -e "${YELLOW}     Luego ejecuta: cd frontend && npm install${NC}"
fi

# ── Verificación final ────────────────────────────────────────
echo -e "\n${CYAN}${BOLD}══════════════════════════════════════════${NC}"
echo -e "${GREEN}${BOLD}  ✅ SETUP COMPLETADO${NC}"
echo -e "${CYAN}${BOLD}══════════════════════════════════════════${NC}"
echo ""
echo -e "${BOLD}Estructura del proyecto:${NC}"
echo "  smartbin-ai/"
echo "  ├── dataset/raw/{organico,reciclable,no_reciclable}/  ← Pon tus imágenes aquí"
echo "  ├── config/config.yaml                                ← Configuración central"
echo "  ├── labeling/                                         ← Pipeline del dataset"
echo "  ├── training/                                         ← Entrenamiento"
echo "  ├── backend/                                          ← FastAPI"
echo "  └── frontend/                                         ← React"
echo ""
echo -e "${BOLD}Próximos pasos:${NC}"
echo ""
echo -e "  ${YELLOW}1. Coloca tus imágenes en dataset/raw/{categoria}/${NC}"
echo -e "  ${YELLOW}2. source venv/bin/activate${NC}"
echo -e "  ${YELLOW}3. python labeling/01_organize_dataset.py${NC}"
echo -e "  ${YELLOW}4. python labeling/02_split_dataset.py${NC}"
echo -e "  ${YELLOW}5. python labeling/03_augment_dataset.py${NC}"
echo -e "  ${YELLOW}6. python labeling/04_dataset_stats.py${NC}"
echo -e "  ${YELLOW}7. python training/train_classifier.py${NC}"
echo ""
echo -e "${CYAN}  Para activar el entorno siempre:${NC}"
echo -e "  ${BOLD}source venv/bin/activate${NC}"
echo ""
