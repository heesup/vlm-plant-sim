#!/bin/bash
#SBATCH --output=logs/ollama_batch_inference_%x_%j.log
#SBATCH --error=logs/ollama_batch_inference_%x_%j.log

# 저장소 루트/스크립트 위치 계산 (어느 디렉터리에서 실행해도 동일하게 동작)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

# 로그 파일 경로 변수 설정
LOG_FILE="${PROJECT_ROOT}/logs/ollama_batch_inference_%x_%j.log"

# =============================================================================
# OLLAMA ENVIRONMENT CONFIGURATION
# =============================================================================
# Override bashrc settings - use smaller context length
# 32K context uses ~4GB KV cache, leaving room for model weights and compute
export OLLAMA_CONTEXT_LENGTH=32768
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_NUM_GPU=1

# Unique port for this job to avoid conflicts when multiple jobs run on same node
OLLAMA_PORT=$((11434 + 0))
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT}"

# 중단 신호(Ctrl+C 등) 발생 시 실행될 함수
cleanup() {
    echo -e "\n[$(date)] Job interrupted on Ellie (SIGINT/SIGTERM detected)." >> $LOG_FILE
    if [ ! -z "$OLLAMA_PID" ]; then
        echo "Killing Ollama server (PID: $OLLAMA_PID)..." >> $LOG_FILE
        kill $OLLAMA_PID
    fi
    echo "Exiting gracefully..." >> $LOG_FILE
    exit 1
}

# Trap 설정: INT(Ctrl+C), TERM 신호를 받으면 cleanup 함수 실행
trap cleanup INT TERM

# 실행 시작 정보 기록
echo "====================================================" >> $LOG_FILE
echo "Running inference on Ellie (Dedicated Ollama Server)" >> $LOG_FILE
echo "Job started at: $(date)" >> $LOG_FILE
echo "Model: gemma3:4b | Context: $OLLAMA_CONTEXT_LENGTH | Port: $OLLAMA_PORT" >> $LOG_FILE
echo "====================================================" >> $LOG_FILE

# Ollama 서버 백그라운드 실행
echo "[$(date)] Starting Ollama server..." >> $LOG_FILE
ollama serve > "${LOG_FILE%.log}_ollama.log" 2>&1 &
OLLAMA_PID=$!

# 서버가 준비될 때까지 대기 (최대 60초)
echo "[$(date)] Waiting for Ollama server to respond on port $OLLAMA_PORT..." >> $LOG_FILE
MAX_RETRIES=60
RETRY_COUNT=0
while ! curl -s "http://127.0.0.1:${OLLAMA_PORT}/api/tags" > /dev/null; do
    sleep 1
    RETRY_COUNT=$((RETRY_COUNT + 1))
    if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
        echo "Error: Ollama server failed to start within $MAX_RETRIES seconds." >> $LOG_FILE
        kill $OLLAMA_PID
        exit 1
    fi
done
echo "[$(date)] Ollama server is ready." >> $LOG_FILE

# 메인 프로세스 실행
python "${SCRIPT_DIR}/ollama_batch_inference.py" \
        --start 0 \
        --end 100 \
        --model gemma3:4b \
        --dataset-dir "${PROJECT_ROOT}/data/raw/2025_Davis/HELIOS_Prospect_ISO12800_5m" \
        --dap 10 30 50 70 90 ${RETRY_FLAG} --retry-failed >> $LOG_FILE 2>&1

# 실행 종료 및 서버 정리
echo "[$(date)] Cleaning up Ollama server (PID: $OLLAMA_PID)..." >> $LOG_FILE
kill $OLLAMA_PID

# 실행 종료 시간 기록
echo "====================================================" >> $LOG_FILE
echo "Job finished successfully on Ellie at: $(date)" >> $LOG_FILE
echo "====================================================" >> $LOG_FILE