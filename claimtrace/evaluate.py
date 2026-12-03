"""Part 3 evaluation: group split, claim queries, exact target ranks, metrics, slices."""
import json
import random
import time
from collections import Counter, defaultdict

import numpy as np

from claimtrace import config
from claimtrace.data import Patent, normalize_title
from claimtrace.index import Index, build_index, encode, tokenize
from claimtrace.search import Filters, search_encoded
from claimtrace.train import train, training_pairs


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
    check_split(patents, split)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "split.json").write_text(json.dumps(split, indent=2))
    return split


def check_split(patents: list[Patent], split: dict) -> None:
    """Recompute groups from the patents, so the check does not trust the split code."""
    group_of = {p.doc_number: group_key(p) for p in patents}
    shared_docs = set(split["train"]) & set(split["test"])
    shared_groups = {group_of[d] for d in split["train"]} & {group_of[d] for d in split["test"]}
    print(f"split check: {len(shared_docs)} doc numbers and {len(shared_groups)} groups "
          "in both train and test")
    assert not shared_docs and not shared_groups, "train/test leak"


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
    lengths = [len(ids) for ids in index.encoder.tokenizer([q["text"] for q in queries])["input_ids"]]
    long = sum(n > index.encoder.max_seq_length for n in lengths)
    return {"queries": len(queries), "headless": sum(q["headless"] for q in queries),
            "same_cpc_slice": sum(q["same_cpc_slice"] for q in queries),
            "longer_than_max_seq_length": long, "max_seq_length": index.encoder.max_seq_length,
            "share_longer": round(long / len(queries), 4),
            "train_pairs": len(training_pairs(index, split["train"]))}


def reciprocal(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= config.MRR_K else 0.0


def paired_bootstrap(new: list[dict], old: list[dict], key: str, rows: list[int]) -> dict:
    """Delta MRR@10 with a 95% CI from resampling queries; wins/losses/ties compare full ranks."""
    diff = np.array([reciprocal(new[i][key]) - reciprocal(old[i][key]) for i in rows])
    rng = np.random.default_rng(config.SEED)
    means = diff[rng.integers(0, len(diff), (config.BOOTSTRAP_RESAMPLES, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    worst = len(new) + 1  # stand-in rank for a target that was never scored
    a = np.array([new[i][key] or worst for i in rows])
    b = np.array([old[i][key] or worst for i in rows])
    return {"n": len(rows), "delta_mrr@10": round(float(diff.mean()), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
            "wins": int((a < b).sum()), "losses": int((a > b).sum()), "ties": int((a == b).sum())}


def compare(runs: dict) -> list[dict]:
    out = []
    for system, baseline in config.COMPARISONS:
        new, old = runs[system], runs[baseline]
        assert [r["doc_number"] for r in new] == [r["doc_number"] for r in old]
        same_cpc = [i for i, r in enumerate(new) if r["same_cpc_slice"]]
        for name, key, rows in (("overall", "rank", list(range(len(new)))),
                                ("same_cpc", "rank_same_cpc", same_cpc)):
            out.append({"system": system, "baseline": baseline, "slice": name,
                        **paired_bootstrap(new, old, key, rows)})
    return out


def overlap_stats(index: Index, queries: list[dict]) -> dict:
    """Descriptive only: per query, the best share of its BM25 tokens found in one own passage."""
    shares = []
    for q in queries:
        own = np.flatnonzero(index.passage_patent == index.by_doc[q["doc_number"]])
        texts = [index.texts[i] for i in own if index.kinds[i] in config.EVAL_KINDS]
        q_tokens = set(tokenize([q["text"]])[0])
        shares.append(max(len(q_tokens & set(t)) / max(len(q_tokens), 1) for t in tokenize(texts)))
    s = np.array(shares)
    return {"n": len(s), "median": round(float(np.median(s)), 4),
            "p10": round(float(np.percentile(s, 10)), 4),
            f"at_or_above_{config.OVERLAP_HIGH}": int((s >= config.OVERLAP_HIGH).sum())}


def tables(systems: dict, comparisons: list[dict]) -> str:
    lines = ["| system | slice | n | Hit@1 | Hit@10 | Hit@30 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for system, slices in systems.items():
        for name, m in slices.items():
            cells = [f"{m[key]:.3f}" if m["n"] else "n/a" for key in ("hit@1", "hit@10", "hit@30", "mrr@10")]
            lines.append(f"| {system} | {name} | {m['n']} | " + " | ".join(cells) + " |")
    lines += ["", "| system | baseline | slice | n | ΔMRR@10 | 95% CI | wins / losses / ties |",
              "|---|---|---|---|---|---|---|"]
    for c in comparisons:
        low, high = c["ci95"]
        lines.append(f"| {c['system']} | {c['baseline']} | {c['slice']} | {c['n']} "
                     f"| {c['delta_mrr@10']:+.3f} | [{low:+.3f}, {high:+.3f}] "
                     f"| {c['wins']} / {c['losses']} / {c['ties']} |")
    return "\n".join(lines) + "\n"


def print_report(split: dict, stats: dict, overlap: dict) -> None:
    print(f"split: {split['groups']} groups, {split['groups_with_more_than_one_patent']} with more "
          f"than one patent; train {len(split['train'])}, test {len(split['test'])} patents")
    print(f"queries {stats['queries']} (headless {stats['headless']}); same-CPC slice "
          f"{stats['same_cpc_slice']}; longer than {stats['max_seq_length']} tokens: "
          f"{stats['longer_than_max_seq_length']} ({stats['share_longer']:.1%})")
    print(f"training pairs (first claim item, own title. abstract) in train split: {stats['train_pairs']}")
    print(f"word overlap (descriptive): {overlap}\n")


def prepare() -> tuple[Index, dict]:
    """Build or reuse the base index, the fine-tuned model, and the ft index."""
    if not (config.INDEX_DIR / config.INDEX_NAME / "manifest.json").exists():
        build_index()
    base = Index.load()
    split = make_split(base.patents)
    trained = not (config.FT_MODEL_DIR / "modules.json").exists()  # written last by model.save
    if trained:
        train(base, split["train"])
    if trained or not (config.INDEX_DIR / config.FT_INDEX_NAME / "manifest.json").exists():
        build_index(config.FT_INDEX_NAME, str(config.FT_MODEL_DIR))
    return base, split


def run_eval() -> None:
    start = time.perf_counter()
    base, split = prepare()
    indexes = {name: base if name == config.INDEX_NAME else Index.load(name)
               for name, _ in config.EVAL_SYSTEMS.values()}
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
    comparisons = compare(runs)
    stats, overlap = query_stats(base, split, queries), overlap_stats(base, queries)
    out = {"split": {k: v for k, v in split.items() if k not in ("train", "test")},
           "query_stats": stats, "overlap": overlap, "kinds": config.EVAL_KINDS,
           "same_cpc_min_patents": config.SAME_CPC_MIN_PATENTS, "systems": systems,
           "comparisons": comparisons, "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES}
    (config.RESULTS_DIR / "eval.json").write_text(json.dumps(out, indent=2))
    (config.RESULTS_DIR / "metrics.md").write_text(tables(systems, comparisons))
    print_report(split, stats, overlap)
    print(tables(systems, comparisons))
    print("wrote results/eval.json, metrics.md, split.json, runs/*.jsonl")
    print(f"total {time.perf_counter() - start:.1f}s")


def load_runs() -> dict[str, dict[str, int | None]]:
    runs = {}
    for system in config.EVAL_SYSTEMS:
        lines = (config.RESULTS_DIR / "runs" / f"{system}.jsonl").read_text().splitlines()
        runs[system] = {row["doc_number"]: row["rank"] for row in map(json.loads, lines)}
    return runs


def error_case(index: Index, query: dict, runs: dict, system: str, rank: str) -> list[str]:
    doc, chars = query["doc_number"], config.ERROR_TEXT_CHARS
    p = index.patents[index.by_doc[doc]]
    vector = encode(index.encoder, [query["text"]])[0]
    top = search_encoded(index, query["text"], vector, Filters(), rank, config.ERROR_TOP, config.EVAL_KINDS)
    lines = [f"Query (first claim item, headless={query['headless']}): "
             f"{query['text'][:config.ERROR_QUERY_CHARS]}", "", f"Target: {p.title}", "",
             f"Target abstract: {p.abstract[:chars]}", "", "| " + " | ".join(runs) + " |",
             "|" + "---|" * len(runs),
             "| " + " | ".join(str(r[doc] or "not scored") for r in runs.values()) + " |", "",
             f"Top {config.ERROR_TOP} retrieved by {system}:", ""]
    lines += [f"{r.rank}. {r.doc_number} {r.title} [{r.evidence_kind}: {r.evidence_ref}] "
              f"{r.evidence_text[:chars]}" for r in top]
    return lines + [""]


def write_error_cases() -> None:
    runs = load_runs()
    ft = Index.load(config.FT_INDEX_NAME)
    split = json.loads((config.RESULTS_DIR / "split.json").read_text())
    queries = {q["doc_number"]: q for q in make_queries(ft, split["test"])}
    worst = len(ft.patents) + 1  # stand-in rank for a target that was never scored

    def rank(system: str, doc: str) -> int:
        return runs[system][doc] or worst

    docs = sorted(queries)  # stable sorts below then break ties by doc number
    misses = sorted(docs, key=lambda d: -rank("hybrid-ft", d))[: config.ERROR_MISSES]
    losses = [d for d in docs if rank("dense-ft", d) > rank("dense-base", d)]
    regressions = sorted(losses, key=lambda d: (rank("dense-base", d) - rank("dense-ft", d),
                         reciprocal(runs["dense-ft"][d]) - reciprocal(runs["dense-base"][d])))
    out = ["# Error cases", "",
           "Overall eval run: abstract and description passages of all 640 patents, no filters.",
           f"Hybrid-ft misses: the {config.ERROR_MISSES} largest hybrid-ft target ranks.",
           f"Dense-ft regressions: the {config.ERROR_REGRESSIONS} largest rank increases over dense-base, "
           "ties broken by reciprocal-rank loss, then doc number.", ""]
    for n, doc in enumerate(misses, start=1):
        out += [f"## {n}. hybrid-ft miss: {doc}", ""] + error_case(ft, queries[doc], runs, "hybrid-ft", "hybrid")
    for n, doc in enumerate(regressions[: config.ERROR_REGRESSIONS], start=len(misses) + 1):
        out += [f"## {n}. dense-ft regression vs dense-base: {doc}", ""]
        out += error_case(ft, queries[doc], runs, "dense-ft", "dense")
    (config.RESULTS_DIR / "error_cases.md").write_text("\n".join(out))
    print(f"wrote results/error_cases.md ({len(misses)} misses, "
          f"{min(len(regressions), config.ERROR_REGRESSIONS)} of {len(regressions)} dense-ft regressions)")
