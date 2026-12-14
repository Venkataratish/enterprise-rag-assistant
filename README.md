# Enterprise RAG Assistant

![Project card](card.png)

[![CI](https://github.com/Venkataratish/enterprise-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Venkataratish/enterprise-rag-assistant/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/language-Python-blue.svg)

## Evaluation / Proof

| Item | Result |
| --- | --- |
| Tests | 5 passing |
| Sample recall@2 | 1.0 |
| Abstention | Weak evidence |
| Retrieval | TF-IDF — no embeddings yet |

A dependency-free document question-answering project that demonstrates the core
retrieval-augmented generation (RAG) pipeline: document loading, chunking,
retrieval, cited answers, abstention when evidence is weak, and retrieval
evaluation.

> **Current status:** Version 1 is a local foundation. It uses TF-IDF retrieval
> and returns cited source passages instead of generating text with an LLM.
> This makes it runnable without an API key and easy to test. Embeddings, a
> vector database, and LLM answer generation are planned next steps, not
> features claimed by this version.

## Why this design?

Many RAG demos fail because retrieval is never measured. This project starts
with the parts that decide whether answers can be trusted:

1. Load `.txt` and `.md` documents.
2. Split documents into overlapping chunks.
3. Build a TF-IDF index.
4. Retrieve the most relevant chunks with cosine similarity.
5. Return the source passages with citations.
6. Abstain when retrieval confidence is too low.
7. Measure recall@k against labelled questions.

## Run it

Python 3.11 or newer is required. There are no third-party dependencies.

```bash
PYTHONPATH=src python -m rag_assistant ask "How do I request paid time off?"
PYTHONPATH=src python -m rag_assistant ask "What should I do if my account is locked?"
```

Use your own documents by placing `.txt` or `.md` files in a folder:

```bash
PYTHONPATH=src python -m rag_assistant ask "Your question" --data path/to/documents
```

## Evaluate retrieval

```bash
PYTHONPATH=src python -m rag_assistant eval --top-k 2
```

The sample evaluation checks whether the expected source document appears in
the top-k retrieved chunks and reports recall@k with per-question details.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
data/sample/          Fictional sample documents
data/eval.jsonl       Labelled retrieval questions
src/rag_assistant/    Chunking, TF-IDF index, answering, evaluation, CLI
tests/                Unit tests
```

## Limitations

- TF-IDF matches words, so it can miss synonyms that embeddings would catch.
- Answers are extractive passages, not newly generated summaries.
- The index is rebuilt in memory for each run.
- Sample documents are fictional and included only for testing.

## Roadmap

- [ ] Add sentence embeddings behind the same retrieval interface.
- [ ] Persist chunks and vectors in a vector database.
- [ ] Add an LLM generation step that must cite retrieved evidence.
- [ ] Add faithfulness and answer-quality evaluation.
- [ ] Expose the assistant through a FastAPI service.
- [ ] Add document-level access control for enterprise use.
