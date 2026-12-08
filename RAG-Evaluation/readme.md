# RAG Evaluation

A practical implementation of **Retrieval-Augmented Generation (RAG) Evaluation** using Python, Qdrant, Sentence Transformers, Groq, and an LLM-as-a-Judge approach.

Building a RAG pipeline is only one part of the work. We also need to evaluate whether it retrieves relevant information and generates answers that are supported, relevant, and correct.

This project evaluates a Qdrant-based RAG pipeline using a **Golden Dataset** — a collection of questions with known expected answers.

## What Are We Evaluating?

This implementation evaluates five important dimensions of a RAG system:

| Metric | What it evaluates |
|---|---|
| Context Precision | How many retrieved chunks are relevant? |
| Context Recall | Did retrieval find enough information to answer the question? |
| Faithfulness | Are generated claims supported by retrieved context? |
| Answer Relevancy | Does the answer actually address the question? |
| Answer Correctness | Does the answer match the expected answer? |

The evaluation scores are generated using an LLM judge. They are useful signals for identifying weaknesses, not objective guarantees of system quality.

## Project Structure

```text
RAG/
│
├── rag-evaluation/
│   ├── rag_evaluation.py
│   └── README.md
│
├── knowledge.json
├── .env
└── README.md
```

The evaluation script uses the existing `knowledge.json` file in the repository root.

## How the Evaluation Pipeline Works

For every question in the golden dataset, the implementation:

1. Retrieves the top three matching documents from Qdrant.
2. Displays the retrieved chunks and similarity scores.
3. Combines the retrieved documents into a context.
4. Sends the question and context to Groq to generate an answer.
5. Evaluates retrieval quality and answer quality using five metrics.
6. Stores the scores.
7. Prints a diagnosis for metrics below the configured threshold.
8. Calculates average scores across all test questions.

### Evaluation Architecture

```text
                Golden Dataset
                      |
                      v
                Test Question
                      |
                      v
               Query Embedding
                      |
                      v
                 Qdrant Search
                      |
                      v
               Retrieved Context
                      |
             +--------+--------+
             |                 |
             v                 v
       Generate Answer   Evaluate Retrieval
             |            Precision & Recall
             v                 |
       Generated Answer        |
             |                 |
             +--------+--------+
                      |
                      v
               Evaluate Answer
                      |
             +--------+--------+
             |        |        |
             v        v        v
        Faithfulness Relevancy Correctness
                      |
                      v
               Scores & Diagnosis
```

## The Five Evaluation Metrics

### 1. Context Precision

Context Precision measures how many retrieved chunks are relevant to the user's question.

In this implementation, the LLM judge evaluates every retrieved chunk individually and determines whether it contains useful information for answering the question.

The simplified calculation is:

```text
Context Precision =
    Relevant Retrieved Chunks
    --------------------------
    Total Retrieved Chunks
```

**Example**

Suppose a user asks:

"What is the annual leave policy?"

The retriever returns three chunks:

- Chunk 1: Annual leave policy.
- Chunk 2: Employee attendance policy.
- Chunk 3: Annual leave approval process.

Two chunks are relevant.

```text
Context Precision = 2 / 3

Context Precision = 0.67
```

A low score suggests that retrieval is returning too much unrelated information.

**Implementation:**

```python
context_precision(question, retrieved_docs)
```

### 2. Context Recall

Context Recall evaluates whether the retrieved context contains enough information to produce the expected answer.

The judge receives:

- User question.
- Retrieved context.
- Ground-truth answer.

It then evaluates how much of the required information is present.

The implementation uses this scoring scale:

| Score | Meaning |
|---|---|
| 1.0 | All important information is present |
| 0.7 | Most important information is present |
| 0.5 | Some important information is present |
| 0.0 | Required information is absent |

A low score suggests that retrieval may be missing important information.

**Implementation:**

```python
context_recall(question, context, ground_truth)
```

### 3. Faithfulness

Faithfulness checks whether the claims in the generated answer are supported by the retrieved context.

It does not independently verify whether the retrieved context is true. It checks whether the generated answer is grounded in the context.

**Example**

Retrieved Context:

```text
Employees receive 20 days of annual leave.
```

Generated Answer:

```text
Employees receive 20 days of annual leave.
```

This answer is supported by the context.

But if the generated answer says:

```text
Employees receive 30 days of annual leave.
```

That claim is not supported by the retrieved context.

The implementation uses this scoring scale:

| Score | Meaning |
|---|---|
| 1.0 | All claims are supported |
| 0.7 | Mostly supported with minor issues |
| 0.5 | Some claims are supported |
| 0.0 | Unsupported or contradictory |

**Implementation:**

```python
evaluate_faithfulness(question, context, answer)
```

### 4. Answer Relevancy

Answer Relevancy checks whether the generated answer actually addresses the user's question.

An answer can contain correct information but still be irrelevant if it does not answer what the user asked.

The implementation uses this scoring scale:

| Score | Meaning |
|---|---|
| 1.0 | Directly answers the question |
| 0.7 | Mostly answers the question |
| 0.5 | Partially answers the question |
| 0.0 | Completely off-topic |

**Implementation:**

```python
evaluate_relevancy(question, answer)
```

### 5. Answer Correctness

Answer Correctness compares the generated answer against the expected ground-truth answer.

This is different from Faithfulness:

- **Faithfulness:** Is the answer supported by the retrieved context?
- **Correctness:** Does the answer match the expected answer?

An answer can be faithful to incorrect source information and still be incorrect compared with the ground truth.

The implementation uses this scoring scale:

| Score | Meaning |
|---|---|
| 1.0 | Completely correct |
| 0.7 | Mostly correct with minor omissions |
| 0.5 | Partially correct |
| 0.0 | Incorrect or contradictory |

**Implementation:**

```python
evaluate_correctness(answer, ground_truth)
```

## Understanding the Golden Dataset

The golden dataset contains questions for which we already know the expected answers.

Each test case contains:

- `id`: Unique identifier.
- `question`: The question sent to the RAG system.
- `ground_truth`: The expected answer.
- `expected_information`: A description of what the retrieved context should contain.

Example:

```python
{
    "id": 1,
    "question": "How many vacation days do I get?",
    "ground_truth": (
        "Employees receive 20 days of paid annual leave per year."
    ),
    "expected_information": (
        "The retrieved context should contain the annual leave allowance."
    )
}
```

**Important:** In the current implementation, `ground_truth` is used for Context Recall and Answer Correctness. The `expected_information` field is not yet used by the evaluation functions.

Keep the golden dataset aligned with the actual knowledge base. Conflicting reference answers can make evaluation scores misleading.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Qdrant Cloud | Vector storage and retrieval |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Groq | LLM inference |
| openai/gpt-oss-120b | Answer generation and LLM judge |
| python-dotenv | Environment variable management |

The embedding model produces 384-dimensional vectors, matching the Qdrant collection configuration.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/JawadSher/RAG.git

cd RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install groq sentence-transformers qdrant-client python-dotenv
```

### 4. Configure Environment Variables

Create a `.env` file in the repository root:

```env
GROQ_API_KEY=your_groq_api_key

QDRANT_URL=your_qdrant_cluster_url

QDRANT_API_KEY=your_qdrant_api_key
```

Get your credentials:

- [Groq Console](https://console.groq.com/)
- [Qdrant Cloud](https://cloud.qdrant.io/)

Never commit your actual API keys or `.env` file.

### 5. Prepare Your Knowledge Base

The evaluation script reads the existing root-level `knowledge.json`.

Example:

```json
[
  {
    "category": "leave",
    "text": "Employees receive 20 days of paid annual leave per year.",
    "isActive": true
  }
]
```

The script embeds the `text` field of each document. It does not currently filter documents based on `isActive`.

### 6. Run the Evaluation

Run this command from the repository root:

```bash
python rag-evaluation/rag_evaluation.py
```

The script connects to Qdrant, prepares the knowledge collection, and evaluates every question in the golden dataset.

The first run may take longer because the embedding model may need to be downloaded.

## Understanding the Results

For each test question, the script displays:

- Retrieved documents.
- Qdrant similarity scores.
- Generated answer.
- Context Precision.
- Context Recall.
- Faithfulness.
- Answer Relevancy.
- Answer Correctness.
- Diagnostic messages.

At the end, it calculates the average score for each metric across all test questions.

The implementation uses `0.7` as a diagnostic threshold. This is a configurable heuristic, not a universal standard for production RAG systems.

## How to Interpret Low Scores

| Low Metric | Possible Problem | What to Investigate |
|---|---|---|
| Context Precision | Too many irrelevant chunks | Chunk quality, filters, top_k |
| Context Recall | Important information is missing | Knowledge base, chunking, retrieval limit |
| Faithfulness | Unsupported claims | Prompt and retrieved context |
| Answer Relevancy | Answer does not address the question | Answer-generation prompt |
| Answer Correctness | Answer differs from expected answer | Ground truth, source data, retrieval and generation |

These are diagnostic directions, not guaranteed fixes. Change one variable at a time and rerun the same evaluation set.

## Important Limitations

This is an educational implementation rather than a production evaluation framework.

1. **LLM-as-a-judge is approximate.** Scores depend on the judge model, prompt, and wording.
2. **Small golden dataset.** Five questions are not enough to establish reliable performance across a real application.
3. **Ground-truth consistency.** Expected answers must match the actual source knowledge.
4. **Collection recreation.** The script deletes the existing Qdrant collection named `rag_eval` before creating it again. Do not store important data in this collection.
5. **Simplified precision.** The current calculation counts relevant chunks and divides by total retrieved chunks. It is not rank-weighted Average Precision.
6. **Unused expected information.** The `expected_information` field is currently descriptive and is not used in scoring.
7. **API usage.** Each question triggers multiple LLM calls, which adds latency and API usage.
8. **Fixed embedding configuration.** The collection uses 384-dimensional cosine vectors.

## Future Improvements

- Increase the size of the golden dataset.
- Align every test case with the actual knowledge base.
- Use `expected_information` to evaluate retrieval coverage.
- Add unanswerable questions.
- Save evaluation results to JSON or CSV.
- Compare different `top_k` values.
- Track latency and token usage.
- Add human-reviewed evaluation labels.
- Separate indexing from evaluation.
- Add error handling for API and judge failures.

## Related Resources

- [Main RAG Repository](https://github.com/JawadSher/RAG)
- [RAG Article on Medium](https://medium.com/@jawadsher/understanding-rag-evaluation-a-deep-dive-into-the-5-essential-metrics-c31a797b1aba)

---

**Author:** Jawad Sher

- GitHub: [JawadSher](https://github.com/JawadSher)
- Medium: [@jawadsher](https://medium.com/@jawadsher)
