"""Shared settings for the whole project. Change values here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Processed files written by prepare_data.py
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
FEWSHOT_PATH = DATA_DIR / "fewshot.csv"
CATEGORIES_PATH = DATA_DIR / "categories.txt"

# Sampling
SEED = 42
N_CLASSES = 6            # keep the 6 most common products
TEST_PER_CLASS = 50      # 6 x 50 = 300 test complaints (fits the free daily quota)
TRAIN_PER_CLASS = 1000   # used only by the baseline, no API calls
FEWSHOT_PER_CLASS = 2    # examples shown to the LLM in few-shot mode
MAX_CHARS = 2000         # truncate very long complaints

# Column names in the CFPB export
COL_ID = "Complaint ID"
COL_TEXT = "Consumer complaint narrative"
COL_LABEL = "Product"

# Gemini API free tier (default back end).
# Free tier for Gemini 3.5 Flash Lite: 15 requests/minute, 500 requests/day.
# Copy the exact model id from Google AI Studio ("Get code") if this one is rejected.
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_RPM = 14          # one below the limit, to be safe

# Optional: open-source model via Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_MODEL = GEMINI_MODEL

# Evaluation
N_BOOTSTRAP = 1000
N_ERROR_REVIEW = 30


def model_tag(model: str) -> str:
    """Safe file-name version of a model id."""
    return model.replace(":", "-").replace("/", "-")
