"""Paths and tunable values. No other module holds magic numbers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "patent_data_small"
INDEX_DIR = ROOT / "index"
INDEX_NAME = "base"

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64
SEED = 13

RRF_K = 60
DEFAULT_K = 10
EVIDENCE_CHARS = 300

# A numbered claim item: "2 . The ...", "1 - 5 . (canceled)", "1 .- 15 . (canceled)".
# The trailing whitespace stops "1.5 mm ..." from reading as claim 1.
CLAIM_NUM_RE = r"^\s*(\d+)\s*\.?\s*(?:-\s*(\d+)\s*)?\.(?:\s+|$)"
CLAIM_REF_RE = r"\bclaims?\s+\d+"
DEP_WINDOW = 250
CANCELLED_PREFIXES = ("(canceled)", "(cancelled)")
