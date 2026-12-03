# An Intelligent Document Question Answering System Using Generative AI

A Streamlit application for asking questions about a PDF using retrieval-augmented generation (RAG). The app extracts text from the PDF, retrieves relevant passages, and uses a Groq-hosted language model to answer from those passages with page-aware citations. It also includes an evaluation tab for measuring retrieval, answer quality, and out-of-document abstention.

## Features

- Upload and index a text-based PDF.
- Ask questions in natural language and inspect the retrieved passages, page numbers, and cosine similarity scores.
- Tune chunk size, overlap, and retrieval top-k from the sidebar.
- Evaluate with LLM-generated questions or a CSV of your own questions.
- Measure retrieval quality, faithfulness, reference-answer correctness, latency, and abstention behavior.
- Download per-question evaluation results as CSV.

## How it works

1. `rag_core.py` extracts text page by page with `pypdf`, splits it into sentence-aware chunks that do not cross page boundaries, embeds chunks with Cohere, and builds a normalized-vector FAISS index.
2. A question is embedded with Cohere and matched against the index using inner-product similarity (cosine similarity for normalized vectors).
3. The top matching passages are sent to a Groq chat model. The model is instructed to answer only from the provided context, cite excerpts as `[1]`, `[2]`, and return `This information is not found in the document.` when the context does not contain the answer.
4. `evaluation.py` builds or loads evaluation questions, runs the same retrieval and generation pipeline, and computes metrics.

The index is cached in the Streamlit session and rebuilt when the uploaded PDF, chunk settings, or embedding model changes.

## Requirements

- Python 3.9 or newer
- Cohere API key for embeddings
- Groq API key for answer generation and LLM-based evaluation

Install the Python dependencies:

```bash
python -m pip install streamlit cohere groq pandas numpy faiss-cpu pypdf
```

## Run the app

Optionally provide API keys as environment variables:

```bash
export COHERE_API_KEY="your-cohere-api-key"
export GROQ_API_KEY="your-groq-api-key"
```

Then start Streamlit:

```bash
streamlit run app.py
```

You can also enter the API keys in the app's sidebar. Upload a PDF, then use the **Ask** tab. The default models are `embed-english-light-v3.0` for Cohere embeddings, `openai/gpt-oss-20b` for answer generation, and `openai/gpt-oss-120b` for evaluation judging. The generation and judge model names can be changed in the sidebar; use a stronger judge model when possible.

## Using the app

### Ask questions

Upload a PDF containing extractable text and enter a question. The answer appears with citations to the retrieved excerpts. Expand **Retrieved context** to see each passage, its PDF page, and its similarity score. The sidebar lets you adjust:

- **Chunk size (chars):** 200–1500; default 800.
- **Chunk overlap (chars):** 0–300; default 100. Overlap is bounded internally to at most half the chunk size.
- **Top-K chunks:** 1–8; default 4. These passages are supplied to the answer model.

### Evaluate the system

Open the **Evaluate** tab after indexing a PDF. Choose **Synthetic (LLM-generated)** to create questions and reference answers from document chunks, or **My own CSV** to provide a labeled evaluation set. Synthetic evaluation defaults to 15 questions and allows 5–40. Out-of-document questions can be included to test whether the system abstains when the answer is not in the PDF.

For a manual CSV, include a `question` column. These additional columns are optional:

| Column | Purpose |
| --- | --- |
| `reference_answer` | Reference answer used for LLM-judged correctness and token F1. |
| `gold_evidence` | Verbatim sentence or phrase from the PDF used to score retrieval. This is preferred because it remains valid across chunk sizes. |
| `gold_page` | 1-based PDF page used as a coarser retrieval label when `gold_evidence` is not supplied. |

Example:

```csv
question,reference_answer,gold_evidence,gold_page
"What method did the authors use?","They used a survey.","Participants completed a structured survey.",4
```

The question is required; reference answers and retrieval labels are optional. If no retrieval label is supplied, retrieval metrics for that question are unavailable. For meaningful reported results, use a carefully reviewed, manually labeled CSV rather than relying only on synthetic questions.

The results view shows aggregate metrics and each question's answer, retrieved rank, abstention, and timing where applicable. Use **Download results CSV** to save the detailed results.

## Evaluation metrics

- **Hit@k:** Whether a gold evidence span, chunk, or page appears among the top `k` retrieved results.
- **MRR:** Mean reciprocal rank of the first matching gold result.
- **Faithfulness:** Fraction of answer claims the judge finds directly supported by retrieved context.
- **Correctness:** LLM-judged agreement with the supplied reference answer (`correct` = 1, `partial` = 0.5, `incorrect` = 0).
- **Token F1:** Token-overlap score against the reference answer; a secondary signal that penalizes overly verbose answers.
- **False-refusal rate:** Fraction of answerable questions for which the system abstains.
- **Correct-abstention rate (OOD):** Fraction of out-of-document questions for which the system abstains.
- **Mean retrieval/generation time:** Average time spent in retrieval and answer generation per question.

Metrics requiring labels or references are left unavailable when those inputs are not provided. Faithfulness and correctness use the configured Groq judge model and are therefore model-based estimates, not ground truth.

## Limitations

- PDFs must contain extractable text. Scanned or image-only PDFs are not OCR-processed and may produce no indexable text.
- Answers are limited to the retrieved passages; retrieval misses can lead to abstentions or incomplete answers.
- Embedding, generation, and LLM judging require network access and may incur API usage charges or rate limits.
- Evaluation results depend on the selected models, question set, and gold labels. Synthetic questions are useful for quick checks but are not a substitute for reviewed evaluation data.
