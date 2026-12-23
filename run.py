"""Start CASHGUARD:  python run.py   then open http://localhost:8000"""

import os
from pathlib import Path

import uvicorn

from cashguard.train import MODEL

env = Path(__file__).parent / ".env"
if env.exists():
    for line in env.read_text().splitlines():
        key, eq, value = line.strip().partition("=")
        if eq and not key.startswith("#"):
            os.environ.setdefault(key, value)

if __name__ == "__main__":
    if not MODEL.exists():
        raise SystemExit("No trained model yet. Run:  python -m cashguard.train")
    uvicorn.run("cashguard.app:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
