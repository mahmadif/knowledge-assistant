### Knowledge Assistant

A modular, evaluation-driven Retrieval-Augmented Generation (RAG) system for answering questions grounded in internal documentation. It supports multiple document sources, interchangeable LLM backends, source-attributed responses, and explicit abstention when the available evidence is insufficient:
- Two ingestion sources: Confluence (via API) or local `.md` / `.txt` directories.
- Local embeddings: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` on CPU, normalized embeddings, cosine distance in ChromaDB.
- Switchable LLM backend: local models through Ollama or Azure OpenAI.
- Grounded answers: numbered source labels and a fixed abstention behaviour when the context is insufficient.
- Gradio chat UI showing the answer and its sources.
- Retrieval evaluation using `Hit@k` and `MRR`.
- Generation evaluation using faithfulness, answer correctness and abstention metrics.
- Offline unit tests, automated linting and CI.

#### Getting started

Requires Python 3.10+ (developed on 3.11).

For local generation, e.g. `ollama pull qwen2.5:3b`.
`
git clone https://github.com/mahmadif/knowledge-assistant.git
`
`make install` or
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

#### Usage

```bash
python ingest.py --source local --path data/handbook --reset
# or: make index

python app.py
# or make run
```

#### Evaluation

Evaluation is performed against a curated question-answer dataset covering direct lookups, multi-hop questions and unanswerable queries.
The evaluation framework measures both retrieval quality and answer generation quality, enabling systematic comparison of different configurations and retrieval strategies.

`make eval` on `eval/golden_dataset.json`.

Initial baseline results (`qwen2.5:3b`, chunk size 1000 / overlap 150, `k = 3`):
* Multi-source `Hit@3`: 100.0%
* `MRR`: 0.97
* Faithfulness: 94.4%
* Answer correctness: 94.4%

_These results represent an initial benchmark on a limited documentation corpus and should not be interpreted as production performance._
  
#### Future Directions
* Expand the evaluation dataset and validate performance on larger documentation collections.
* Implement incremental indexing with page-level upserts and document deduplication.
* Systematically benchmark chunking, retrieval and embedding configurations.
* Introduce a stronger, independent LLM judge.
* Explore hybrid retrieval and reranking.

#### Agentic RAG – Ongoing Development

The project is being extended with an experimental self-reflective Agentic RAG workflow, complementing the existing conventional RAG pipeline.

The workflow introduces:

* Query analysis: identifies question complexity and decomposes multi-part questions when needed.
* Retrieval grading: evaluates retrieved context for relevance and evidence sufficiency.
* Iterative retrieval: refines search queries and retrieves additional evidence when necessary.
* Answer verification: checks generated answers against retrieved evidence and determines whether further retrieval or abstention is appropriate.

The conventional RAG pipeline remains available as a baseline and fallback, allowing both approaches to be compared using the same knowledge base and evaluation dataset.
