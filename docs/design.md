# claimtrace at 10M patents

The Part 1 behavior stays the same: passages, filters before scoring, max over passages, RRF. What changes is approximate search and job tracking.

## Components

| Component | Choice | Holds |
|---|---|---|
| Object storage | S3 | Raw weekly files, never modified |
| Ingest workers | Containers on a queue | Parse, missing-data policy, passages, embeddings |
| Postgres | Primary and replica | `patents`, `passages`, `jobs`, `index_versions` |
| BM25 engine | OpenSearch | Passage text, filter fields `cpc`, `pub_date`, `title_norm` |
| Vector index | Qdrant | Passage vectors, same filter fields as payload indexes |
| Search service | Stateless HTTP | Encoder named by the active index version |

Postgres is the source of truth. The two engines are rebuildable copies. The passage ID is `doc_number:kind:ref`, so all writes are upserts and retries cannot create duplicates. I kept vectors in a separate engine because they are bound by RAM and the text index is not.

## Pipelines

**Initial load.** One job per weekly file. A worker parses it, writes Postgres, and cuts passages into batches of 10,000. GPU workers embed each batch into a new Qdrant collection, and a loader writes the same batch to a new OpenSearch index. When all batches finish, a validation step compares counts across the three stores and runs the eval set. Then an alias switch activates the version.

**Weekly ingest.** A Thursday job copies the new USPTO file to S3 and runs the same steps against the active version.

**Query path.** Encode the query. Send BM25 and vector queries in parallel, each with the filters, so each engine searches only eligible passages. Take the top 1,000 passages from each, reduce to patents by max, fuse with RRF, and fetch evidence from Postgres.

Pre-filtering matters for correctness, not only speed. RRF uses ranks, so a post-filter ranks against ineligible patents. In the benchmark, post-filter top-10 lists shared 9.25 to 9.75 patents with pre-filter lists (`results/bench.json`).

Keyword filters need an inverted index. The benchmark keyword scan took 3.24 ms for 640 patents. Scaled linearly to 10M, that is an estimated 50.5 s per query (3.24 ms × 15,625). In OpenSearch it is a term lookup.

**Encoder change.** Each index version records its encoder ID, like `manifest.json` in Part 1. Build the new collection beside the old one, run the eval set, then move the alias. Keep the old collection 7 days for rollback. The service encodes queries with the active version's encoder only.

## Cost

Inputs from `results/build.json`: 50.425 passages per patent (32,272 / 640) and 781.4 passages/s embedding on Apple MPS (32,272 / 41.3 s).

| Item | Arithmetic | Result |
|---|---|---|
| Passages | 50.425 × 10M | 504.25M |
| Vectors, float32 | 504.25M × 384 × 4 bytes | 774.5 GB |
| Vectors, int8 | 504.25M × 384 × 1 byte | 193.6 GB |
| HNSW links | 504.25M × 128 bytes (assumption: M=16) | 64.5 GB |
| BM25 index, no stored text | 504.25M × 319.4 bytes (bm25s per passage) | 161.1 GB |
| Embedding, measured rate | 504.25M / 781.4 per s | 179.3 hours |
| Embedding, GPU | 504.25M / 5,000 per s (assumption), $1 per GPU-hour (assumption) | 28.0 hours, $28 |
| Vector RAM: int8 vectors plus HNSW links in RAM, float32 on disk | (193.6 + 64.5) = 258.1 GB × $5 per GB-month (assumption) | $1,290 per month |
| Weekly ingest | 7,000 patents (assumption) × 50.425 / 781.4 per s | 7.5 minutes |

All results are estimates.

Priced items: about $1,290 per month plus a one-off $28 for embedding. Postgres, OpenSearch nodes and S3 are not priced.

## Errors and status

- A failed batch retries 3 times with backoff, then goes to a dead-letter queue with its error and input file.
- The `jobs` table has one row per batch: file, index version, status, attempts, and counts read, kept, dropped, flagged, embedded, indexed. A status page reads it.
- Nightly: compare counts across the three stores, and rerun the Part 3 eval set. Alert if Hit@10 falls below the value recorded at activation.

## Challenges

**Filtered ANN recall.** A narrow filter like B60D (20 of 640 patents) leaves few eligible HNSW nodes, and recall drops. First answer: below 50,000 eligible passages (assumption), scan them exactly, as Part 1 does. Weakness: the threshold needs tuning, and mid-selectivity filters can still lose recall.

**Re-embedding cost.** Each encoder change re-embeds 504.25M passages, and vector RAM doubles during the switch. First answer: test new encoders on a 1% sample index first. Weakness: a sample can miss regressions in rare CPC areas.

**Duplicate and defective records.** Here, 613 of 640 patents have headless claim items and 119 have no description (`results/build.json`). Corrections and family members add near-duplicates. First answer: `doc_number` is the key, the latest publication wins, defects get flags, and text is never rebuilt. Weakness: family members have different numbers, so related results repeat until family IDs are added.
