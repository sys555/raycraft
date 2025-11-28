#!/bin/bash

# GPU RayCraft HTTP Server /¨,

set -e

# œršI
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# ·Ö,@(îU
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${GREEN}================================${NC}"
echo -e "${GREEN}  GPU RayCraft HTTP Server${NC}"
echo -e "${GREEN}================================${NC}"
echo ""

# ¾n PYTHONPATH
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/MineStudio_gpu:${PYTHONPATH}"
echo -e "${YELLOW}[1/4]${NC} PYTHONPATH ò¾n"
echo "  - ${PROJECT_ROOT}"
echo "  - ${PROJECT_ROOT}/MineStudio_gpu"
echo ""

# Àå Python ¯ƒ
echo -e "${YELLOW}[2/4]${NC} Àå Python ¯ƒ..."
if ! python3 -c "import ray, fastapi, uvicorn" 2>/dev/null; then
    echo -e "${RED}ï: :Å„ Python ${NC}"
    echo "÷‰Å"
    echo "  pip install ray fastapi uvicorn pillow"
    exit 1
fi
echo -e "${GREEN}   Python ¯ƒÀåÇ${NC}"
echo ""

# Àå GPU
echo -e "${YELLOW}[3/4]${NC} Àå GPU..."
if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
    echo -e "${GREEN}   ÀK0 ${GPU_COUNT} * GPU${NC}"
else
    echo -e "${YELLOW}    *ÀK0 nvidia-smi÷nÝ GPU q¨ò‰Å${NC}"
fi
echo ""

# ¾nØ¤Âp
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-info}"

# ã}äLÂp
while [[ $# -gt 0 ]]; do
    case $1 in
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --log-level)
            LOG_LEVEL="$2"
            shift 2
            ;;
        --help)
            echo "(Õ: $0 [	y]"
            echo ""
            echo "	y:"
            echo "  --host HOST         Ñ,0@ (Ø¤: 0.0.0.0)"
            echo "  --port PORT         Ñ,ïã (Ø¤: 8000)"
            echo "  --log-level LEVEL   å×§+ (Ø¤: info)"
            echo "  --help              >:.©"
            echo ""
            echo "¯ƒØÏ:"
            echo "  HOST                Ñ,0@"
            echo "  PORT                Ñ,ïã"
            echo "  LOG_LEVEL           å×§+"
            echo "  MC_INIT_TIMEOUT     MC Ë…ö (ÒØ¤ 900)"
            exit 0
            ;;
        *)
            echo -e "${RED}*åÂp: $1${NC}"
            echo "( --help å.©"
            exit 1
            ;;
    esac
done

# /¨¡h
echo -e "${YELLOW}[4/4]${NC} /¨ GPU HTTP Server..."
echo "  - 0@: http://${HOST}:${PORT}"
echo "  - å×§+: ${LOG_LEVEL}"
echo "  - yî9îU: ${PROJECT_ROOT}"
echo ""
echo -e "${GREEN}¡hc(/¨...${NC}"
echo -e "${GREEN}¿î http://${HOST}:${PORT}/docs å API ‡c${NC}"
echo ""

cd "${PROJECT_ROOT}"

python3 -m uvicorn raycraft_gpu.http_server:app \
    --host "${HOST}" \
    --port "${PORT}" \
    --log-level "${LOG_LEVEL}" \
    --reload
