"""Part 3 evaluation: group split, claim queries, exact target ranks, metrics, slices."""
import json
import random
from collections import Counter, defaultdict

import numpy as np

from claimtrace import config
from claimtrace.data import Patent, normalize_title
from claimtrace.index import Index, encode
from claimtrace.search import Filters, search_encoded


def group_key(p: Patent) -> tuple[str, str]:
    # Title alone would lump unrelated patents together: TIRE covers 47 of them.
    return normalize_title(p.title), normalize_title(p.abstract)[: config.GROUP_ABSTRACT_CHARS]


def make_split(patents: list[Patent]) -> dict:
    groups = defaultdict(list)
    for p in patents:
        groups[group_key(p)].append(p.doc_number)
    keys = sorted(groups)
    random.Random(config.SEED).shuffle(keys)
    n_test = round(len(keys) * config.EVAL_TEST_FRACTION)
    split = {
        "seed": config.SEED,
        "groups": len(keys),
        "groups_with_more_than_one_patent": sum(len(groups[k]) > 1 for k in keys),
        "train": sorted(doc for k in keys[n_test:] for doc in groups[k]),
        "test": sorted(doc for k in keys[:n_test] for doc in groups[k]),
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "split.json").write_text(json.dumps(split, indent=2))
    return split


def make_queries(index: Index, test_docs: list[str]) -> list[dict]:
    """Query = the test patent's first non-cancelled claim item; target = that patent."""
    sizes = Counter(p.cpc[:4] for p in index.patents)
    queries = []
    for doc in test_docs:
        p = index.patents[index.by_doc[doc]]
        if p.claims:
            queries.append({"doc_number": doc, "text": p.claims[0].text,
                            "headless": p.claims[0].headless, "subclass": p.cpc[:4],
                            "same_cpc_slice": sizes[p.cpc[:4]] >= config.SAME_CPC_MIN_PATENTS})
    return queries


def target_rank(index: Index, query: dict, vector, rank: str, filters: Filters) -> int | None:
    results = search_encoded(index, query["text"], vector, filters, rank, len(index.patents),
                             config.EVAL_KINDS)
    return next((r.rank for r in results if r.doc_number == query["doc_number"]), None)


def run_system(index: Index, rank: str, queries: list[dict]) -> list[dict]:
    texts = [q["text"] for q in queries]
    vectors = [None] * len(queries) if rank == "bm25" else encode(index.encoder, texts)
    rows = []
    for q, vector in zip(queries, vectors):
        same_cpc = Filters(cpc=[q["subclass"]])
        rows.append({"doc_number": q["doc_number"], "headless": q["headless"],
                     "same_cpc_slice": q["same_cpc_slice"],
                     "rank": target_rank(index, q, vector, rank, Filters()),
                     "rank_same_cpc": target_rank(index, q, vector, rank, same_cpc)
                     if q["same_cpc_slice"] else None})
    return rows


def metrics(ranks: list[int | None]) -> dict:
    """A missing rank (target never scored) counts as a miss."""
    if not ranks:
        return {"n": 0}
    r = np.array([np.inf if x is None else x for x in ranks], dtype=float)
    out = {"n": len(r)}
    for k in config.HIT_KS:
        out[f"hit@{k}"] = round(float(np.mean(r <= k)), 4)
    out[f"mrr@{config.MRR_K}"] = round(float(np.mean(np.where(r <= config.MRR_K, 1 / r, 0))), 4)
    return out


def slice_metrics(rows: list[dict], bm25_miss: set[str]) -> dict:
    return {
        "overall": metrics([r["rank"] for r in rows]),
        "same_cpc": metrics([r["rank_same_cpc"] for r in rows if r["same_cpc_slice"]]),
        "bm25_miss": metrics([r["rank"] for r in rows if r["doc_number"] in bm25_miss]),
    }


def query_stats(index: Index, split: dict, queries: list[dict]) -> dict:
    train = [index.patents[index.by_doc[d]] for d in split["train"]]
    lengths = [len(ids) for ids in index.encoder.tokenizer([q["text"] for q in queries])["input_ids"]]
    long = sum(n > index.encoder.max_seq_length for n in lengths)
    return {"queries": len(queries), "headless": sum(q["headless"] for q in queries),
            "same_cpc_slice": sum(q["same_cpc_slice"] for q in queries),
            "longer_than_max_seq_length": long, "max_seq_length": index.encoder.max_seq_length,
            "share_longer": round(long / len(queries), 4),
            "train_pairs": sum(bool(p.claims and p.abstract) for p in train)}


def print_report(split: dict, stats: dict, systems: dict) -> None:
    print(f"split: {split['groups']} groups, {split['groups_with_more_than_one_patent']} with more "
          f"than one patent; train {len(split['train'])}, test {len(split['test'])} patents")
    print(f"queries {stats['queries']} (headless {stats['headless']}); same-CPC slice "
          f"{stats['same_cpc_slice']}; longer than {stats['max_seq_length']} tokens: "
          f"{stats['longer_than_max_seq_length']} ({stats['share_longer']:.1%})")
    print(f"training pairs (first claim item, own abstract) in train split: {stats['train_pairs']}\n")
    print("| system | slice | n | Hit@1 | Hit@10 | Hit@30 | MRR@10 |\n|---|---|---|---|---|---|---|")
    for system, slices in systems.items():
        for name, m in slices.items():
            cells = [f"{m.get(key, float('nan')):.3f}" for key in ("hit@1", "hit@10", "hit@30", "mrr@10")]
            print(f"| {system} | {name} | {m['n']} | " + " | ".join(cells) + " |")


def run_eval() -> None:
    indexes = {name: Index.load(name) for name, _ in config.EVAL_SYSTEMS.values()}
    base = indexes[config.INDEX_NAME]
    split = make_split(base.patents)
    queries = make_queries(base, split["test"])
    (config.RESULTS_DIR / "runs").mkdir(exist_ok=True)
    runs = {}
    for system, (index_name, rank) in config.EVAL_SYSTEMS.items():
        runs[system] = run_system(indexes[index_name], rank, queries)
        lines = "".join(json.dumps(row) + "\n" for row in runs[system])
        (config.RESULTS_DIR / "runs" / f"{system}.jsonl").write_text(lines)
    bm25_miss = {r["doc_number"] for r in runs["bm25"]
                 if r["rank"] is None or r["rank"] > config.BM25_MISS_K}
    systems = {system: slice_metrics(rows, bm25_miss) for system, rows in runs.items()}
    stats = query_stats(base, split, queries)
    out = {"split": {k: v for k, v in split.items() if k not in ("train", "test")},
           "query_stats": stats, "kinds": config.EVAL_KINDS,
           "same_cpc_min_patents": config.SAME_CPC_MIN_PATENTS, "systems": systems}
    (config.RESULTS_DIR / "eval.json").write_text(json.dumps(out, indent=2))
    print_report(split, stats, systems)
    print(f"\nwrote results/eval.json, results/split.json, results/runs/*.jsonl")
