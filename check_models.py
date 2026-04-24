"""
check_models.py — List currently available free models on OpenRouter.

Usage:
    python check_models.py

Prints all free models that have active endpoints right now.
Paste any working model name into your .env as OPENROUTER_MODEL.
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv(override=True)
API_KEY = os.getenv("OPENROUTER_API_KEY", "")

if not API_KEY:
    print("[ERROR] OPENROUTER_API_KEY not set in .env")
    sys.exit(1)

try:
    import requests
except ImportError:
    print("requests not installed. Run: pip install requests")
    sys.exit(1)

print("\n Checking OpenRouter for available free models…\n")

r = requests.get(
    "https://openrouter.ai/api/v1/models",
    headers={"Authorization": f"Bearer {API_KEY}"},
    timeout=15,
)

if r.status_code != 200:
    print(f"[ERROR] API returned {r.status_code}: {r.text}")
    sys.exit(1)

models = r.json().get("data", [])

free_models = [
    m for m in models
    if ":free" in m.get("id", "") or
    (m.get("pricing", {}).get("prompt") in ("0", "0.0", 0, 0.0))
]

if not free_models:
    print("No free models found — check your API key or try again later.")
    sys.exit(0)

print(f"{'Model ID':<55} {'Context':<12} {'Name'}")
print("-" * 90)
for m in sorted(free_models, key=lambda x: x["id"]):
    model_id  = m.get("id", "?")
    ctx       = m.get("context_length", "?")
    name      = m.get("name", "")
    print(f"{model_id:<55} {str(ctx):<12} {name}")

print(f"\n Total free models: {len(free_models)}")
print("\n Copy any model ID above into your .env:")
print("   OPENROUTER_MODEL=<model-id-here>\n")
