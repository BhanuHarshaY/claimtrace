"""Passages, BM25, embeddings, and the on-disk index with its manifest."""
import json
import time
from collections import Counter
from pathlib import Path

import bm25s
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from claimtrace import config
from claimtrace.data import Patent, data_hash, load_patents


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(model_id: str) -> SentenceTransformer:
    return SentenceTransformer(model_id, device=pick_device())


def encode(model, texts: list[str], progress: bool = False) -> np.ndarray:
    vectors = model.encode(texts, batch_size=config.BATCH_SIZE, show_progress_bar=progress)
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(texts, stopwords="en", return_ids=False, show_progress=False)


def abstract_text(p: Patent) -> str:
    """The abstract passage: "title. abstract". Training uses the same text as its positive."""
    return ". ".join(part for part in (p.title, p.abstract) if part)


def build_passages(patents: list[Patent]) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Return (patent row, kind, ref, text) for every passage, in a fixed order."""
    rows, kinds, refs, texts = [], [], [], []

    def add(row: int, kind: str, ref: str, text: str) -> None:
        rows.append(row)
        kinds.append(kind)
        refs.append(ref)
        texts.append(text)

    for row, p in enumerate(patents):
        head = abstract_text(p)
        if head:
            add(row, "abstract", "abstract", head)
        for i, claim in enumerate(p.claims, start=1):
            ref = f"claim item {i} (headless)" if claim.headless else f"claim {claim.num}"
            add(row, "claim", ref, claim.text)
        for i, paragraph in enumerate(p.paragraphs, start=1):
            add(row, "description", f"para {i}", paragraph)
    return np.array(rows, dtype=np.int64), kinds, refs, texts


class Index:
    """Patents, passages, BM25, embeddings, and the encoder that made the embeddings."""

    def __init__(self, patents: list[Patent], emb: np.ndarray, bm25: bm25s.BM25, model_id: str):
        self.patents = patents
        self.passage_patent, kinds, self.refs, self.texts = build_passages(patents)
        self.kinds = np.array(kinds)
        self.emb = emb
        self.bm25 = bm25
        self.model_id = model_id
        self.by_doc = {p.doc_number: row for row, p in enumerate(patents)}
        self._encoder = None

    @property
    def encoder(self) -> SentenceTransformer:
        # Loaded on first dense query so bm25-only searches never load the model.
        if self._encoder is None:
            self._encoder = load_model(self.model_id)
        return self._encoder

    @classmethod
    def load(cls, name: str = config.INDEX_NAME) -> "Index":
        folder = config.INDEX_DIR / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["data_hash"] != data_hash():
            raise SystemExit(f"data changed since index '{name}' was built; run build again")
        patents = load_patents(quiet=True)
        emb = np.load(folder / "embeddings.npy")
        index = cls(patents, emb, bm25s.BM25.load(folder / "bm25"), manifest["model_id"])
        if len(index.texts) != manifest["passages_total"]:
            raise SystemExit("passage count differs from manifest; run build again")
        return index


def build_index(name: str = config.INDEX_NAME, model_id: str = config.MODEL_ID) -> None:
    start = time.perf_counter()
    patents = load_patents()
    _, kinds, _, texts = build_passages(patents)
    counts = dict(Counter(kinds))
    print(f"passages {len(texts)}", counts)

    t = time.perf_counter()
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts), show_progress=False)
    print(f"bm25 index: {time.perf_counter() - t:.1f}s")

    model = load_model(model_id)
    print(f"embedding on {model.device}")
    t = time.perf_counter()
    emb = encode(model, texts, progress=True)
    embed_seconds = time.perf_counter() - t
    print(f"embeddings {emb.shape}: {embed_seconds:.1f}s")

    folder = config.INDEX_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "embeddings.npy", emb)
    bm25.save(folder / "bm25")
    manifest = {
        "model_id": model_id,
        "data_hash": data_hash(),
        "patents": len(patents),
        "passages_total": len(texts),
        "passages_by_kind": counts,
        "embed_seconds": round(embed_seconds, 1),
        "build_seconds": round(time.perf_counter() - start, 1),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {folder}  total {manifest['build_seconds']}s")
    flags = dict(sorted(Counter(f for p in patents for f in p.flags).items()))
    write_build_results(name, folder, manifest, str(model.device), flags)


def disk_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def write_build_results(name: str, folder: Path, manifest: dict, device: str, flags: dict) -> None:
    """Copy build facts to results/, because index/ is never committed."""
    build = {
        "patents": manifest["patents"],
        "passages_total": manifest["passages_total"],
        "passages_by_kind": manifest["passages_by_kind"],
        "patents_flagged": flags,
        "embed_seconds": manifest["embed_seconds"],
        "device": device,
        "index_bytes": disk_bytes(folder),
        "embeddings_bytes": disk_bytes(folder / "embeddings.npy"),
        "bm25_bytes": disk_bytes(folder / "bm25"),
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    # A non-base index never overwrites results/build.json.
    path = config.RESULTS_DIR / ("build.json" if name == config.INDEX_NAME else f"build_{name}.json")
    path.write_text(json.dumps(build, indent=2))
    print(json.dumps(build, indent=2))
    print(f"wrote {path}")
