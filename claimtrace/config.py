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
# A cancelled item: number or range, then any of ".", ":", "-" or nothing, then "(canceled)".
# Covers "17 . (canceled)", "1 - 5 . (canceled)", "1 .- 15 . (canceled)", "1 - 15 : (canceled)",
# and "1 - 10 (canceled)".
CANCELLED_RE = r"^\s*\d+[\s.:\-\d]*\(cancell?ed\)"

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

# Part 3 evaluation. Fixed before any test-set run.
EVAL_TEST_FRACTION = 0.2
GROUP_ABSTRACT_CHARS = 100
EVAL_KINDS = ["abstract", "description"]  # claims left out, so a query cannot match its own text
HIT_KS = (1, 10, 30)
MRR_K = 10
BM25_MISS_K = 10
# Same-CPC slice only for subclasses with at least this many patents (B60B, B60C here).
# Smaller subclasses leave so few candidates that the hit is automatic.
SAME_CPC_MIN_PATENTS = 100
EVAL_SYSTEMS = {  # system -> (index name, rank mode)
    "bm25": ("base", "bm25"),
    "dense-base": ("base", "dense"),
    "hybrid-base": ("base", "hybrid"),
    "dense-ft": ("ft", "dense"),
    "hybrid-ft": ("ft", "hybrid"),
}
COMPARISONS = [("dense-ft", "dense-base"), ("hybrid-ft", "hybrid-base")]  # (system, baseline)
BOOTSTRAP_RESAMPLES = 1000
OVERLAP_HIGH = 0.9  # descriptive statistic only, not used for any decision

# Part 3 training. Fixed before any fine-tuned test-set run.
FT_MODEL_DIR = ROOT / "models" / "claimtrace-ft"
FT_INDEX_NAME = "ft"
TRAIN_BATCH_SIZE = 16
TRAIN_LR = 2e-5
TRAIN_EPOCHS = 3
TRAIN_WARMUP_RATIO = 0.1
MAX_SEQ_LENGTH = 256

# Error cases (results/error_cases.md): raw content, notes are written in the README.
ERROR_MISSES = 3  # largest hybrid-ft target ranks
ERROR_REGRESSIONS = 2  # largest dense-ft rank increases over dense-base
ERROR_TOP = 3
ERROR_QUERY_CHARS = 300
ERROR_TEXT_CHARS = 200
