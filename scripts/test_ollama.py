import base64
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "data/raw/2025_Davis/HELIOS_20260215/dap_10_plot_12_12_0000.jpeg"

with open(IMAGE_PATH, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "model": "gemma3:4b",
    "messages": [
        {
            "role": "user",
            "content": "Image 1:",
            "images": [b64]
        },
        {
            "role": "assistant",
            "content": "ok"
        },
        {
            "role": "user",
            "content": "Image 2:",
            "images": [b64]
        }
    ],
    "stream": False
}

try:
    r = requests.post("http://127.0.0.1:11434/api/chat", json=payload)
    print("Status:", r.status_code)
    print("Text:", r.text[:200])
except Exception as e:
    print("Exception:", e)
