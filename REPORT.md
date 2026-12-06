# KnowledgeLens: report

KnowledgeLens is a semantic search engine and a retrieval-augmented question answering system
over the Markdown guides of Labs 02 to 08 of the CSAI302 course (19 files, about 22,000 words,
246 passages at the default 120-word chunking). It contains its own chunker, TF-IDF embedder,
exact k-NN, simplified HNSW graph, prompt builder, extractive answerer, and evidence rule. Only
NumPy is used.

Headline results:

- **Vector search.** On 5,000 clustered 64-dimensional vectors, HNSW with ef = 10 reaches mean
  recall@10 of 0.990 while comparing 160 vectors per query, against 5,000 for exact search.
  ef = 50 reaches recall 1.000 with 208 comparisons.
- **Refusals.** Both unanswerable questions were refused: the unrelated cookie question and the
  question built on the unsupported premise "Raft".
- **Answers.** Of the three answerable questions, one is answered correctly, one is answered
  partly, and one is answered wrongly. Every citation resolves to a retrieved passage and every
  cited sentence is quoted verbatim. Section 5 gives the evidence for each case.

## 1. Design choices

**Chunking (`chunking.py`).** Each file is split at its headings, so a chunk never crosses a
section and every citation points to one section. Fenced code blocks are removed because the
guides' code is not prose that answers questions. Table rows become sentences (`Term; Meaning.`),
list markers and Markdown emphasis are stripped, and links keep their text. The section's words are
then cut into windows of `size` words with `overlap` words shared with the next window. The window
ends at the end of the section, so no tail piece is duplicated. Each chunk has a unique identifier
(`lab04/README.md#002`), its source path, and its heading path (for example
`Lab 4 — ... > Concurrent B+ tree (bplus_tree.py)`). The heading path is included in the text that
is embedded, so a question about a section name can match the section. Empty windows are never
emitted.

**Embeddings (`text_index.py`).** TF-IDF with sublinear term frequency, computed from the chunks
themselves and L2-normalized. The tokenizer lower-cases, drops one-character tokens and stopwords
(including question words such as "what" and "explain"), and applies a light plural stemmer.
Because the vocabulary comes from the guides, a query word that never occurs in them contributes
nothing; a question whose words are all unknown has the zero vector, which means "no usable
embedding". TF-IDF was chosen because it needs no download, gives identical vectors on every
machine, and is easy to inspect. Its limit is that it cannot match synonyms that share no words.

**Exact search (`vector_index.ExactIndex`).** Cosine similarity is a dot product of normalized
vectors. The index compares the query with every vector, sorts by score, and breaks ties by index,
so the ranking is deterministic.

**HNSW (`vector_index.HNSWIndex`).** A simplified Hierarchical Navigable Small World graph:

- *Levels.* Each vector draws a top layer from `floor(-ln(U) / ln(M))` with a fixed seed. Layer 0
  holds every vector, and each higher layer holds geometrically fewer.
- *Construction.* For each new vector and each layer it occupies, the candidates are the vectors
  already on that layer. The top 64 by similarity are passed to the HNSW diversity rule, which keeps
  a candidate only if it is closer to the new vector than to every neighbour already kept, and then
  fills the remaining slots with the closest rejected candidates. Up to `M` links are added in each
  layer, links are added in both directions, and an over-full list is trimmed with the same rule
  (layer 0 allows `2M`). Exhaustive candidate selection is allowed by the brief; the diversity rule
  is what keeps clusters connected. Without it, nearest-neighbour links stayed inside one cluster.
- *Query.* Greedy descent from the entry point (a vector on the top layer) through the upper
  layers, then a best-first search on layer 0 using a visited set, a min-heap of candidates, and a
  bounded result heap of size `ef`. The search stops when the best unexplored candidate is worse
  than the worst kept result. The top k distinct results are returned.

**Passages and answers (`rag.py`).** The top k passages are retrieved by the chosen method. The
prompt contains the rules ("answer only from the numbered passages", "cite every factual statement",
"say so if the passages do not answer"), the numbered passages with source and section, and the
question; `--debug` prints it. The answerer is offline and extractive. It scores every sentence of
the retrieved passages by the IDF-weighted share of the question's known terms it contains
(cosine similarity breaks ties), takes the best three, and skips any sentence that is part of a
longer chosen sentence, so no fragment is quoted twice. Each sentence is followed by the number
of the passage it came from. Every sentence is a verbatim substring of a retrieved passage, so
the answer cannot assert anything the retrieved text does not contain.

**Evidence rule.** An answer is returned only when all of these hold:

1. The question has at least one word that occurs in the guides (otherwise the embedding is zero).
2. Every key term of the question occurs in the guides. This is the premise check. A term such as
   "Raft" in a question that is otherwise about leader election can be refused on its own.
3. The best passage's similarity is at least `min_score` (default 0.10).
4. The selected sentences cover at least `min_coverage` (default 0.5) of the question's key terms.

Otherwise the answer is "The course guides do not cover this question.", with the reason.
A similarity threshold alone is not used as proof. The cookie question shows why: its best passage
has similarity 0.26, which is well above the 0.10 threshold, and it was refused only because
"chocolate", "cookie", and "recipe" never occur in the guides. The coverage rule stops a
question with one unknown term from passing on its remaining words: "Why does Raft elect a
leader?" with the premise check disabled is still refused, because only one of its three key terms
(leader) is covered.

**Citations.** Citation numbers are assigned in the order of the retrieved passages that supplied
sentences. Each citation records the chunk identifier, source path, and section. The application
never creates a source identifier that was not retrieved.

## 2. Vector search benchmark (`benchmark.py`)

Data: 5,000 normalized 64-dimensional vectors from 50 Gaussian clusters (seed 42). Queries: 10
normalized vectors from the same clusters (seed 7). M = 12 for every HNSW run. k = 10. Recall is
measured against exact search. Times are means per query on the development machine. The HNSW
graph took 12.1 s to build in the final run; its nodes per layer are 5000, 434, 34, and 5 (layer 0
first).

| Method | ef | Recall@10 (mean) | Similarity computations per query | Time per query (ms) |
|---|---|---|---|---|
| Exact | - | 1.000 | 5,000 | 0.19 |
| HNSW | 10 | 0.990 | 160 | 0.44 |
| HNSW | 50 | 1.000 | 208 | 0.82 |

**Interpretation.** Recall rises from 0.990 to 1.000 for 30% more comparisons, and the
comparisons drop by 96% against exact search. The time column favours exact search. The exact
path is one NumPy matrix product, which runs in compiled code, while the HNSW search is a Python
loop over graph nodes. The comparison count is the implementation-independent cost, and it is
the figure that scales: exact search grows linearly with n, and HNSW grows with the size of its
search. Clustered data is the easy case for HNSW. On unclustered Gaussian vectors in 32 dimensions,
measured during development, the same code reached recall 0.70 at ef = 10 and 0.97 at ef = 50, so
the benchmark's recall should not be read as a general figure.

## 3. HNSW trace of one query (`benchmark.py`, query 0, ef = 50)

```
entry point: node 666 on top layer 3
greedy descent (layer: node reached, cosine to query):
  layer 3: node 1781  cos 0.1301
  layer 2: node 1691  cos 0.8531
  layer 1: node 1365  cos 0.8980
layer 0 best-first search: 50 nodes expanded, 133 distinct nodes visited, candidate list ef = 50
final candidates (node, cosine), best first:
   2282  0.9236  exact
   2811  0.9199  exact
   4507  0.9196  exact
   3796  0.9175  exact
   4327  0.9127  exact
   4856  0.9066  exact
   4068  0.9065  exact
   1205  0.9049  exact
   4285  0.9049  exact
    434  0.9030  exact
recall@10 for this query: 1.00
```

The trace shows the algorithm at work. The query enters at node 666 on the top layer, where the
first greedy step moves to node 1781 with low similarity (0.13). That node is a poor
approximation, but the layer above it carries the search into the right cluster: on layer 2 the
similarity jumps to 0.85 and on layer 1 to 0.90. The layer-0 search then expands 50 nodes,
visits 133 distinct nodes, and keeps 50 candidates, and its 10 best are the exact top 10.

## 4. RAG evaluation design

The five questions and their expected sources were written in `rag_questions.json` before the
evaluation was run. Each answerable question names the file(s) that contain the answer, and each
unanswerable question is marked `abstain`. Each question also lists phrases that a correct answer
should contain. The phrases are used only for the automatic key-fact check.

| ID | Type | Question | Expected |
|---|---|---|---|
| Q1 | Direct factual | What does the order of a B+ tree mean? | `lab04/README.md` (the order is the maximum number of children) |
| Q2 | Paraphrased | Why does the system have to force its log records onto stable storage before it writes a changed page to disk? | `lab08/README.md` (the rule flushedLSN ≥ pageLSN) |
| Q3 | Two passages | How does latch crabbing keep concurrent B+ tree inserts safe, and how does a snapshot let a reader see a consistent version of the data? | `lab04/README.md` and `lab07/README.md` |
| Q4 | Unrelated | What is the best recipe for chocolate chip cookies? | abstain |
| Q5 | Misleading premise | Since Raft elects a new leader after a heartbeat timeout, why does the Raft implementation in Lab 8 use two-phase commit for its elections? | abstain (Raft is not in labs 2 to 8) |

Default configuration: exact search, 120-word chunks with 20-word overlap (246 passages), k = 4,
`min_score` 0.10, `min_coverage` 0.5, premise check on. The same evaluation with HNSW (ef = 50)
gives the same decision and the same answers for every question; its output is in
`evaluation_output_hnsw.txt`.

## 5. The five RAG cases with evidence checks

The automatic checks are: **decision** (answered if and only if the guides support an answer),
**source hit** (an expected file appears among the retrieved passages), **citations valid** (every
cited passage was retrieved and every cited sentence is verbatim in it), and **key facts** (the
phrases appear in the answer). The manual verdict was given after reading each answer in full.

| ID | Decision | Source hit | Citations valid | Key facts | Manual verdict |
|---|---|---|---|---|---|
| Q1 | answered (decision correct) | yes | yes (3 sentences) | no | **Wrong.** The answer is real text from the guide, but it is about R-tree and LSM results. The order sentence is in `lab04/README.md#002`, retrieved at rank 5, so k = 4 misses it. At k = 5 it is retrieved but not selected. |
| Q2 | answered (decision correct) | yes | yes (3 sentences) | no | **Supported and correct,** with noise. The first sentence ("A data page may be written to disk only after every log record that changed it is on stable storage") answers the question and is cited to `lab08/README.md#006`. The key-fact check is a false negative: the guide says `flushedLSN >= pageLSN`, and the answer paraphrases it. Two sentences that follow are flattened table rows. |
| Q3 | answered (decision correct) | yes (lab 4 only) | yes | no | **Partly supported,** and incomplete. The answer contains lab 4 material on the B+ tree and the latching, but nothing from lab 7, so the snapshot half is unanswered. All four retrieved passages come from lab 4. |
| Q4 | abstained (correct) | n/a | n/a | n/a | **Correct refusal.** Refused by the premise check: "chip", "chocolate", "cookie", and "recipe" never occur in the guides. The best passage scored 0.26, so a similarity threshold alone would have answered it. |
| Q5 | abstained (correct) | n/a | n/a | n/a | **Correct refusal.** "Raft", "elect", and "election" never occur in the guides. |

Summary: the decisions are right for all five questions (5/5). All three answerable questions
have an expected source among the retrieved passages (3/3). All citations are valid (5/5). One
answerable answer is fully correct (Q2), one is partly correct (Q3), and one is wrong (Q1).

## 6. Chunk-size and k comparisons (question Q1)

Same TF-IDF model, exact search, `min_score` and `min_coverage` as above. The question is Q1.
"Order chunk rank" is the rank of `lab04/README.md#002` for this query in the given
configuration, measured by the diagnostic run (independent of k).

| Chunks (size / overlap) | k | Order chunk rank | Order chunk retrieved? | Answer contains the key fact? |
|---|---|---|---|---|
| 120 / 20 | 4 | 5 | no | no |
| 120 / 20 | 5 | 5 | yes | no |
| 100 / 20 | 2 | 5 | no | no |
| 100 / 20 | 5 | 5 | yes | **yes** |
| 200 / 40 | 2 | 7 | no | no |
| 200 / 40 | 5 | 7 | no | no |

**Interpretation.** Two effects are visible. First, a larger chunk dilutes the order sentence:
at 200 words the chunk that holds it ranks 7th, so even k = 5 misses it. At 100 or 120 words it
ranks 5th, so k = 5 is the minimum that reaches it. Second, retrieval is not the only step that
matters. At 120 words and k = 5 the chunk is retrieved, yet the answer still omits it, because
the sentence extractor chooses three sentences from the R-tree passages instead (section 7). A
larger k gives the extractor more candidate sentences, but it does not fix the scoring. Overall,
the best setting for this question is the smaller chunk with k = 5, and no setting with k ≤ 4
answers it.

## 7. Failures found and their causes

**Failure 1: the order sentence is outranked during extraction (Q1).** The retrieval is almost
right. The order sentence is the fifth-best passage at 120 and 100 words, and the chunk is
retrieved at k = 5. The problem is the extractor's scoring. The question's first key term "B+"
is dropped by the tokenizer, which keeps only alphanumeric tokens of length two or more, so the
question reduces to "order" and "tree". The sentences about the R-tree match "tree" with a high
IDF weight (3.29), and the order sentence matches only "order" (IDF 3.21). The R-tree sentences
therefore score higher, even though they do not answer the question. A fix would keep "B+" as a
single term (or match "b+ tree" as a phrase), and would give more credit to sentences that match
more than one key term.

**Failure 2: one file dominates the retrieved passages (Q3).** All four retrieved passages come
from lab 4, which has many passages about the B+ tree and concurrency. The lab 7 passages about
snapshots enter the top results only at k = 6 or more (the diagnostic run with k = 8 ranks them 6th
and 7th). A two-part question needs a retrieval step that favours covering both parts, such as
retrieving separately for each part of the question and merging the results. The current system
retrieves once for the whole question, so the stronger lab 4 match takes all four places.

**Failure 3: the phrase check is too strict (Q2).** The automatic key-fact check looked for
"flushedlsn", but the answer paraphrases the rule. It is a false negative. A manual check was
needed. Phrase checks are useful, but they should accept paraphrases or be reviewed by a person.

**Limitation revealed: table rows become noisy sentences (Q2 and Q3).** Markdown tables are
flattened into long sentences such as "Name; Where it lives; Meaning. lsn; each log record; position
of the record in the log. prev_lsn; ...". These sentences share many words with the question, so
they are often selected, and the answers contain them. A better chunker would keep tables as
one unit and select sentences from prose.

## 8. Development history (for transparency)

The evaluation questions and their expected sources were fixed in `rag_questions.json` before
the final evaluation run. The first full run exposed problems, and I changed the system in these
ways, all before the final run:

1. One-character tokens (the `b` in "B+ tree") were removed. They had matched nearly every passage.
2. The premise check was added. A manual test, "How does Raft choose a leader?", was answered from
   disaster-recovery text, because the coverage rule passed with two of three terms.
3. Sentence scoring changed from cosine similarity to IDF-weighted coverage of the question's
   terms, because cosine favoured short sentences that repeated one word.
4. The function-word list was extended. The first run refused the paraphrased question Q2
   because "onto" was treated as a key term.

No question, expected source, or key phrase was changed after the first run. The numbers in
this report come from the final run. Changes 1 to 4 were made for correctness, not to improve the
score of a particular question. The first run also answered Q1 from the LSM and R-tree passages,
and it answered Q3 with the lab 4 table, so those failures predate the changes.

## 9. Limitations

- **Lexical retrieval.** TF-IDF matches words, not meanings. A question with synonyms that do not
  occur in the guides (for example "elect" where the guides say "choose") loses that evidence, and
  the premise check then refuses the question.
- **Refusals can be wrong.** The premise check refuses any question with a key term the guides do not
  contain, including a correct term the guides spell differently. This favours caution over recall.
- **Extractive answers.** The answer can only be sentences from the guides, joined together. It
  cannot combine facts, rephrase, or explain. Two-part questions are answered only partly (Q3).
- **Single retrieval step.** The whole question is retrieved once, so multi-part questions can be
  dominated by one file (Failure 2).
- **Tables and code.** Markdown tables become long sentences; code blocks are removed entirely.
- **Small corpus.** With 246 passages, HNSW has little to gain over exact search: exact search is
  faster in wall-clock time here, and its advantage appears only in comparisons.
- **HNSW construction.** Candidates for each new vector come from an exhaustive scan of its layer, so
  construction is O(n²) in the number of vectors. That is fine for 5,000 vectors (about 12 s), but it
  does not scale to millions. The graph has no deletion and no pruning by age.
- **Benchmark data.** The 5,000-vector experiment uses clustered data, which is easy for HNSW. Only
  10 queries are used, so the means are noisy; the recall difference between ef = 10 and ef = 50 is
  based on very few queries.
- **Key-fact checks are approximate.** They are phrase matches, and Q2 shows a false negative. The
  manual verdicts in section 5 are the real evaluation of answer quality.

## 10. Tests

`python test_search.py` runs 14 tests (all passing; output in `test_output.txt`):

- Exact ranking: the order and scores equal a brute-force search; k larger than the corpus returns
  all vectors.
- HNSW: every vector is on layer 0 and the entry point is on the top layer; results are distinct and
  best first; recall@10 is at least 0.95 on 800 clustered vectors; larger ef does not lower recall.
- Chunking: headings are kept, code blocks and table separators are removed, table rows become
  sentences; no empty chunks; chunk identifiers are unique; neighbouring windows share exactly the
  overlap; invalid configurations are rejected.
- Citations: every citation refers to a retrieved passage, and every cited sentence is verbatim in
  that passage.
- Abstention: an unrelated question, a question about an unknown term (Raft), a question with no
  usable word, and the HNSW method all refuse correctly.