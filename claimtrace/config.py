"""Paths and tunable values. No other module holds magic numbers."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "patent_data_small"
INDEX_DIR = ROOT / "index"
RESULTS_DIR = ROOT / "results"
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

# Benchmark: hybrid rank only. Filters span 3% (B60D) to 100% (none) of the 640 patents.
BENCH_K = DEFAULT_K
BENCH_RUNS = 5
BENCH_WARMUP_PASSES = 2
BENCH_QUERIES = [
    "reduce tire cavity noise with a sound absorbing member inside the tire",
    "spoke that connects the hub to the rim and absorbs impact",
    "trailer hitch ball coupling with a locking mechanism",
    "tire pressure monitoring sensor mounted on the wheel",
    "rubber composition for the tread containing silica and a silane coupling agent",
    "non-pneumatic tire with flexible spokes between the hub and the tread",
    "wheel cover that improves the aerodynamics of an electric vehicle",
    "a tread portion; a pair of sidewall portions; a pair of bead portions; a carcass extending "
    "between the bead portions; and a belt layer disposed radially outside the carcass, wherein "
    "the belt layer comprises steel cords inclined at an angle of 15 to 30 degrees",
]
BENCH_FILTERS = {
    "none": {},
    "cpc B60D (narrow)": {"cpc": ["B60D"]},
    "cpc B60C (broad)": {"cpc": ["B60C"]},
    "keyword rim": {"keywords": ["rim"]},
    "title TIRE": {"title": "TIRE"},
    "cpc B60B + keyword spoke": {"cpc": ["B60B"], "keywords": ["spoke"]},
    "before 2024-10-01": {"before": date(2024, 10, 1)},
}
