# Datasets

The service is benchmarked on public corpora. **No data is committed to this
repository.** `semsearch download <name>` (or `semsearch build <name>`) fetches
each corpus from Hugging Face into `data/`, which is gitignored and kept out of
the Docker build context. Each dataset keeps its own licence. The licence
string below is the one recorded in `src/semsearch/datasets.py`; the
downloaded `dataset.json` carries the same string, and `semsearch download`
prints it.

Check the upstream terms before you use a dataset. **MS MARCO's terms allow
non-commercial research use only.**

## The collections

| Collection | Use | Source on Hugging Face | Split | Licence (as recorded) | Upstream homepage |
|---|---|---|---|---|---|
| `scifact` | Relevance | [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact), qrels [`BeIR/scifact-qrels`](https://huggingface.co/datasets/BeIR/scifact-qrels) | test | CC BY-SA 4.0 (BEIR on Hugging Face); upstream SciFact is CC BY-NC 2.0 | https://github.com/allenai/scifact |
| `nfcorpus` | Relevance | [`BeIR/nfcorpus`](https://huggingface.co/datasets/BeIR/nfcorpus), qrels [`BeIR/nfcorpus-qrels`](https://huggingface.co/datasets/BeIR/nfcorpus-qrels) | test | CC BY-SA 4.0 (BEIR on Hugging Face); upstream NFCorpus: research use | https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/ |
| `fiqa` | Relevance | [`BeIR/fiqa`](https://huggingface.co/datasets/BeIR/fiqa), qrels [`BeIR/fiqa-qrels`](https://huggingface.co/datasets/BeIR/fiqa-qrels) | test | CC BY-SA 4.0 (BEIR on Hugging Face); upstream FiQA-2018: research use | https://sites.google.com/view/fiqa/ |
| `msmarco-<N>`, `msmarco-full` | Scale, relevance at scale | [`BeIR/msmarco`](https://huggingface.co/datasets/BeIR/msmarco), qrels [`BeIR/msmarco-qrels`](https://huggingface.co/datasets/BeIR/msmarco-qrels) | dev | CC BY-SA 4.0 (BEIR on Hugging Face); upstream MS MARCO terms: non-commercial research use only | https://microsoft.github.io/msmarco/ |

Note the upstream terms in the licence column: SciFact upstream is CC BY-NC
2.0, NFCorpus and FiQA-2018 are for research use, and MS MARCO is for
non-commercial research use only.

## What is downloaded

### BEIR test sets: `scifact`, `nfcorpus`, `fiqa`

Three files, fetched whole:

- `BeIR/<name>`: `corpus/corpus-00000-of-00001.parquet`
- `BeIR/<name>`: `queries/queries-00000-of-00001.parquet`
- `BeIR/<name>-qrels`: `test.tsv`

Only queries that have qrels are kept. These corpora are small; they are
fetched again on every `download`.

### MS MARCO passages: `msmarco-<N>` and `msmarco-full`

- `msmarco-<N>` is the first N passages of the BEIR copy of the MS MARCO
  passage corpus: `msmarco-100k`, `msmarco-1m`, or any number with an optional
  `k` or `m` suffix. `msmarco-full` is all 8,841,823 passages.
- Only the parquet row groups that hold those passages are downloaded, through
  HTTP range reads of `BeIR/msmarco` `corpus/corpus-00000-of-00001.parquet`.
  Each row group is cached as `data/raw/msmarco/rg-NNNNN.parquet`, so an
  interrupted download resumes, and larger collections reuse the row groups of
  smaller ones. If a full copy of that file is placed at
  `data/raw/msmarco/corpus.parquet`, it is read directly.
- Queries come from `queries/queries-00000-of-00001.parquet` (downloaded once to
  `data/raw/msmarco/queries.parquet`, resumable), qrels from
  `BeIR/msmarco-qrels` `dev.tsv`.
- **A dev query is kept only if every passage judged for it is inside the
  subset.** This keeps the qrels correct for the subset, but it makes a subset
  easier than the full collection: fewer distractors, and only queries whose
  answers it holds. `dataset.json` records this as its `note`.

## On disk

Each collection is normalised into one layout under
`data/collections/<name>/`:

| File | Content |
|---|---|
| `corpus.parquet` | `doc_id`, `title`, `text`, `source` (the collection name, e.g. `scifact`, `msmarco`) |
| `queries.parquet` | `query_id`, `text` |
| `qrels.tsv` | `query_id`, `doc_id`, `score` (graded relevance) |
| `dataset.json` | Hugging Face repo, split, licence, homepage, and the counts of documents, queries and qrels |

`semsearch info <name>` prints `dataset.json` with the other manifests. To add
a corpus, see [`extending.md`](extending.md#adding-a-corpus).

## What may be committed

| Committed | Never committed |
|---|---|
| Code, tests, docs | Corpora, queries, qrels (`data/`, `*.parquet`) |
| Benchmark results (`benchmarks/results/*.json`) | Embedding shards (`*.npy`) and indexes (`*.lance`, `bm25/`) |
| `.env.example` | Model weights (`models/`, `.cache/`), `.env` |

The benchmark result files hold metrics, parameters and provenance, not data
from the corpora (the LLM-as-judge results also store the sampled query texts
and the ids of the documents they returned).
