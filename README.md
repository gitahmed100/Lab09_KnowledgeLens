# KnowledgeLens: semantic search and RAG over the CSAI302 guides

KnowledgeLens answers natural-language questions from the Markdown guides of Labs 02 to 08.
It finds the most relevant passages with exact k-NN or with a hand-written HNSW graph, builds a
grounded prompt, and answers extractively with citations. When the guides do not support an
answer, it says so.

Only NumPy is needed. The embeddings (TF-IDF), exact search, HNSW, chunking, prompt building,
and answer generation are all written in this folder.

## Files

| File | What it does |
|---|---|
| `main.py` | Command-line application: a question, `--method`, `--k`, chunk settings, evidence rule, `--debug` |
| `chunking.py` | Markdown cleaning, heading paths, code-block removal, overlapping word windows, chunk IDs |
| `text_index.py` | Tokenizer and TF-IDF embedder built from the corpus |
| `vector_index.py` | `ExactIndex` (brute-force cosine k-NN) and `HNSWIndex` (simplified HNSW) |
| `rag.py` | Retrieval, prompt construction, extractive answers, citations, evidence rule, debug output |
| `benchmark.py` | Vector experiment: exact versus HNSW at ef = 10 and 50, with an HNSW query trace |
| `evaluate_rag.py` | Runs the five questions in `rag_questions.json` and the k and chunk-size comparisons |
| `rag_questions.json` | The five evaluation questions, with expected sources and key facts |
| `test_search.py` | 14 executable tests: exact ranking, HNSW, chunking, citations, abstention |
| `fetch_guides.py` | Downloads the 19 guides from the course repository (they are already in `data/guides/`) |
| `data/guides/` | The document collection: 19 Markdown files from Labs 02 to 08 (custom data, included) |
| `REPORT.md` | Design choices, benchmark, HNSW trace, RAG case analysis, comparisons, limitations |
| `requirements.txt` | Dependencies (`numpy`) |

## Setup

From the folder that contains this README:

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Document collection

The guides are already in `data/guides/`, so no download is needed. To rebuild the folder from
the course repository (<https://github.com/7ossam-amir/csai302-course>):

```sh
python fetch_guides.py            # downloads any missing file
python fetch_guides.py --force    # downloads everything again
```

Only Markdown files are indexed. The source paths the application reports are relative to
`data/guides/`, for example `lab04/README.md`.

## Run the application

Ask one question (exact search, the default):

```sh
python main.py "What does the order of a B+ tree mean?"
```

Use HNSW, retrieve 3 passages, and show the full inspection output (retrieval, prompt, answer):

```sh
python main.py "Why must the log be flushed before a dirty page is written?" --method hnsw --k 3 --debug
```

Change the chunking and the evidence rule:

```sh
python main.py "What does MVCC snapshot isolation guarantee for readers?" --chunk-size 200 --overlap 40 --min-score 0.15 --min-coverage 0.6
```

An unsupported question gets an explicit refusal:

```sh
python main.py "What is the best recipe for chocolate chip cookies?" --debug
```

Interactive mode (empty line to quit):

```sh
python main.py
```

Options: `--method exact|hnsw`, `--k N`, `--chunk-size N`, `--overlap N`, `--min-score X`,
`--min-coverage X`, `--no-premise-check`, `--ef N`, `--M N`, `--guides FOLDER`, `--debug`.

## Run the experiments

Vector search benchmark (5,000 vectors, 10 queries; about 10 seconds):

```sh
python benchmark.py
```

RAG evaluation on the five questions, with the k and chunk-size comparisons (writes
`evaluation_results.json`):

```sh
python evaluate_rag.py
python evaluate_rag.py --method hnsw --out evaluation_results_hnsw.json
```

## Run the tests

```sh
python test_search.py
```

All 14 tests should pass in a few seconds.

## Evidence rule (summary)

An answer is given only when all of these hold: the question has at least one word that occurs
in the guides; every key term of the question occurs in the guides (the premise check, which
`--no-premise-check` turns off); the best passage's
similarity is at least `--min-score` (default 0.10); and the chosen sentences cover at least
`--min-coverage` of the question's key terms (default 0.5). Otherwise the answer is
"The course guides do not cover this question.", together with the reason. `REPORT.md` explains
why each rule is there.
