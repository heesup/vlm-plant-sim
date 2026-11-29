#!/bin/bash
# Ollama Server Startup Script with Parallel Processing Support
# Usage: ./run_ollama.sh [NUM_PARALLEL]
#   Default: 8 concurrent requests

# Configuration
NUM_PARALLEL=${1:-8}  # Use first argument or default to 8
LOG_FILE="ollama.log"

echo "=========================================="
echo "Starting Ollama Server"
echo "=========================================="
echo "Configuration:"
echo "  OLLAMA_NUM_PARALLEL: $NUM_PARALLEL"
echo "  OLLAMA_MAX_LOADED_MODELS: 1"
echo "  Log file: $LOG_FILE"
echo "=========================================="

# Stop existing Ollama server
echo "→ Stopping existing Ollama server..."
killall ollama 2>/dev/null
sleep 2

# Set environment variables for parallel processing
export OLLAMA_NUM_PARALLEL=$NUM_PARALLEL
export OLLAMA_MAX_LOADED_MODELS=1

# Start Ollama server in background
echo "→ Starting Ollama server..."
nohup ollama serve > "$LOG_FILE" 2>&1 &
OLLAMA_PID=$!

# Wait for server to start
echo "→ Waiting for server to initialize..."
sleep 4

# Check if server is running
echo "→ Verifying server status..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo ""
    echo "✅ Ollama server started successfully!"
    echo "=========================================="
    echo "Server Details:"
    echo "  PID: $OLLAMA_PID"
    echo "  Parallel requests: $NUM_PARALLEL"
    echo "  Log: tail -f $LOG_FILE"
    echo "=========================================="
    echo "Running processes:"
    ps aux | grep "ollama" | grep -v grep
    echo ""
    echo "💡 Tips:"
    echo "  - Run 'nvidia-smi' to monitor GPU usage"
    echo "  - Run 'tail -f $LOG_FILE' to watch logs"
    echo "  - Increase NUM_PARALLEL if VRAM < 50% used"
    echo ""
else
    echo ""
    echo "❌ Failed to start Ollama server"
    echo "=========================================="
    echo "Recent log entries:"
    tail -30 "$LOG_FILE"
    echo "=========================================="
    exit 1
fi