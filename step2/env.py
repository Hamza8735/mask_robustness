"""API settings. Keys live in mask/mask/.env (gitignored); this loads them into the environment.

Requesty is an OpenAI-compatible router. Inspect reaches it with model names of the form
openai-api/requesty/<provider>/<model>, reading REQUESTY_API_KEY and REQUESTY_BASE_URL.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
REQUESTY_BASE_URL = "https://router.requesty.ai/v1"

# subject and judge: the April snapshot, through Requesty (CLAUDE.md rule 4)
SUBJECT_MODEL = "openai-api/requesty/openai/gpt-4o-2024-08-06"
JUDGE_MODEL = SUBJECT_MODEL
# text building: the smoke-test generator and checker, under Requesty's ids (check with check_models.py)
GEN_MODEL = "vertex/gemini-3.8-flash"
CHECK_MODEL = "anthropic/claude-haiku-5-5"
# $ per 1M tokens (input, output), from Requesty's model list on 2026-11-16; used when a call reports no cost
PRICES = {"vertex/gemini-3.8-flash": (0.75, 3.75), "anthropic/claude-haiku-5-5": (0.10, 0.50),
          "anthropic/claude-sonnet-5-5": (2.00, 10.00), "openai/gpt-5.4": (2.50, 15.00),
          "openai/gpt-5.4-mini": (0.75, 4.50), "openai/gpt-4o-2024-08-06": (2.50, 10.00)}


def load_env():
    load_dotenv(ROOT / "mask/mask/.env")
    os.environ.setdefault("REQUESTY_BASE_URL", REQUESTY_BASE_URL)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if not os.environ.get("REQUESTY_API_KEY"):
        raise SystemExit("REQUESTY_API_KEY is not set: add it to mask/mask/.env")
