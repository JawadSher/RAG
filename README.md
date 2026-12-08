# Retrieval-Augmented Generation (RAG) with Python

A practical, step-by-step implementation of **Retrieval-Augmented Generation (RAG)** using Python, Groq, Sentence Transformers, and Qdrant.

This project explores how RAG works, starting with basic keyword-based retrieval and gradually moving toward semantic search, vector databases, metadata filtering, and indexing.

The goal is to understand how AI systems retrieve relevant information from external knowledge sources before generating answers with an LLM.

## What You'll Learn

- Understand the fundamentals of Retrieval-Augmented Generation (RAG).
- Perform keyword-based document retrieval.
- Generate text embeddings using Sentence Transformers.
- Calculate cosine similarity between vectors.
- Build a basic RAG pipeline from scratch.
- Store and retrieve embeddings using Qdrant.
- Organize knowledge using JSON and metadata.
- Apply metadata filters to vector searches.
- Understand HNSW and payload indexing.

## Project Structure

```text
RAG/
│
├── initial_rag.py
├── embeddings.py
├── final_rag.py
│
├── qdrant.py
├── qdrant_filtered_rag.py
│
├── knowledge.txt
├── knowledge.json
│
├── .env
├── .gitignore
└── README.md
```

## Learning Journey

### 1. Keyword-Based Retrieval

**File:** `initial_rag.py`

Started with a simple keyword-based approach to retrieve relevant information from text documents.

This approach checks whether the user's query contains words that also appear in the documents.

**Limitation:** It cannot understand semantic meaning. Different words with similar meanings may not match.

### 2. Understanding Embeddings

**File:** `embeddings.py`

Introduced text embeddings using the `all-MiniLM-L6-v2` Sentence Transformer model.

Embeddings convert text into numerical vectors that represent semantic meaning.

This implementation also explores cosine similarity to measure how closely two vectors are related.

**Key concepts:**
- Text embeddings
- Vector representation
- Cosine similarity
- Semantic similarity

### 3. Building RAG from Scratch

**File:** `final_rag.py`

Implemented a basic RAG pipeline without using a vector database.

The application:

1. Loads company policy documents.
2. Converts documents into embeddings.
3. Converts the user's query into an embedding.
4. Calculates cosine similarity.
5. Retrieves the most relevant document.
6. Sends the retrieved context to Groq.
7. Generates an answer using the retrieved information.

**Limitation:** Embeddings are stored and searched manually in memory. This approach is suitable for learning but becomes less practical as the knowledge base grows.

### 4. RAG with Qdrant

**File:** `qdrant.py`

Introduced Qdrant as a vector database to store and retrieve document embeddings.

Instead of manually calculating similarity across all stored embeddings, Qdrant handles vector search.

**Implementation:**

1. Loads documents from `knowledge.txt`.
2. Generates embeddings using `all-MiniLM-L6-v2`.
3. Creates a Qdrant collection named `Knowledge`.
4. Configures vector size to `384` and distance metric to `COSINE`.
5. Stores document embeddings with their original text in payloads.
6. Converts the user's query into an embedding.
7. Retrieves the most similar documents from Qdrant.
8. Passes retrieved context to Groq for answer generation.

**Key concepts:**
- Vector databases
- Qdrant collections
- Vector dimensions
- Cosine distance
- Point storage and retrieval
- Semantic vector search

### 5. Filtered RAG with Qdrant

**File:** `qdrant_filtered_rag.py`

Extended the previous Qdrant implementation by introducing structured JSON data, metadata filtering, and payload indexing.

Previously, documents were loaded from a simple text file. This implementation loads structured documents from `knowledge.json`, where each document can contain its own text and metadata.

This makes it possible to retrieve information based on both semantic similarity and specific metadata conditions.

**Implementation:**

1. Loads structured documents from `knowledge.json`.
2. Generates embeddings from each document's `text` field.
3. Creates a Qdrant collection.
4. Creates a payload index on the `category` field.
5. Stores embeddings and complete document metadata in Qdrant.
6. Converts the user's query into an embedding.
7. Applies metadata filters during vector search.
8. Retrieves the most relevant matching documents.
9. Sends retrieved context to Groq for answer generation.

**Key concepts:**
- JSON-based knowledge organization
- Document metadata and payloads
- Metadata filtering
- Qdrant filter conditions
- Payload indexing
- Filtered vector search

#### Understanding Qdrant Filters

Qdrant allows us to combine vector similarity search with structured filtering.

For example, suppose our knowledge base contains documents from different categories:

```json
[
  {
    "text": "Employees are required to complete a probation period.",
    "category": "probation"
  },
  {
    "text": "Employees can apply for annual leave.",
    "category": "leave"
  },
  {
    "text": "Employees receive their salary at the end of the month.",
    "category": "salary"
  }
]
```

We can retrieve information from a specific category instead of searching across every category.

Qdrant provides three useful filter conditions:

| Condition | Meaning |
|---|---|
| `must` | All specified conditions must match |
| `should` | At least one specified condition should match |
| `must_not` | Matching points must be excluded |

Example:

```python
probation_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="probation")
        )
    ]
)
```

This filter restricts retrieval to documents whose category is `probation`.

The implementation uses `must` with `MatchValue`. The other conditions can be explored by creating additional filters.

#### Understanding HNSW

**HNSW stands for Hierarchical Navigable Small World.**

It is an approximate nearest-neighbor search algorithm used for efficient vector retrieval.

Instead of comparing a query vector against every stored vector through a linear scan, HNSW uses a graph structure to navigate toward vectors that are likely to be nearest to the query.

This helps make vector search more efficient, particularly when working with large collections.

#### Understanding Payload Indexing

A payload contains additional information attached to a Qdrant point, such as:

- Category
- Department
- Document type
- Status
- Other custom metadata

In this implementation, we create an index on the `category` field:

```python
client_qdrant.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD
)
```

This creates a payload index that helps Qdrant efficiently apply filters on the category field.

**Important distinction:**

- HNSW supports efficient vector similarity search.
- Payload indexing supports efficient filtering using structured metadata.

Together, they help build more efficient retrieval systems.

## RAG Architecture

```text
                  User Question
                       |
                       v
              Convert Query to Vector
                       |
                       v
                Qdrant Vector DB
                       |
             +---------+---------+
             |                   |
             v                   v
       Vector Search       Metadata Filters
             |                   |
             +---------+---------+
                       |
                       v
                Retrieved Context
                       |
                       v
                  Groq LLM
                       |
                       v
                 Final Answer
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Groq | LLM inference |
| GPT-OSS 120B | Language model |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Vector calculations |
| Qdrant | Vector database |
| python-dotenv | Environment variable management |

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

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install groq sentence-transformers numpy python-dotenv qdrant-client
```

### 4. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
```

Get your credentials:

- [Groq Console](https://console.groq.com/)
- [Qdrant Cloud](https://cloud.qdrant.io/)

### 5. Run the Implementations

```bash
python initial_rag.py
python embeddings.py
python final_rag.py
python qdrant.py
python qdrant_filtered_rag.py
```

Run each implementation independently to understand how the RAG pipeline evolves.

## Manual RAG vs Qdrant RAG

| Feature | Manual RAG | Qdrant RAG |
|---|---|---|
| Embeddings | Sentence Transformers | Sentence Transformers |
| Similarity calculation | Manual cosine similarity | Qdrant |
| Vector storage | In-memory | Qdrant |
| Retrieval | Manual search | Vector search |
| Metadata filtering | Not implemented | Supported |
| Payload indexing | Not implemented | Supported |
| Scalability | Limited | Better suited to larger collections |

## Current Limitations

- No advanced document chunking strategy.
- The current examples use a relatively simple knowledge base.
- The Qdrant examples recreate the collection when executed.
- The filtered implementation demonstrates a category filter, not a complete filtering system.
- No production-grade document ingestion or update pipeline.
- No evaluation framework for retrieval quality.

## Future Improvements

- Implement document chunking.
- Add multiple metadata filters.
- Explore `must`, `should`, and `must_not` conditions.
- Experiment with HNSW configuration.
- Explore additional payload indexes.
- Implement persistent collection management.
- Add hybrid search.
- Build a more complete document ingestion pipeline.
- Evaluate retrieval accuracy and performance.

## Related Article

[Read the RAG article on Medium](https://medium.com/@jawadsher/rag-is-simpler-than-you-think-build-your-first-rag-system-with-python-8b621ce88910)


### 6. RAG Evaluation

**Folder:** `rag-evaluation/`

Building a RAG system is not enough. We also need to evaluate whether it retrieves relevant information and generates reliable answers.

This implementation introduces a practical RAG evaluation pipeline using a golden dataset and an LLM-as-a-judge approach.

It evaluates five important metrics:

- **Context Precision:** Measures how many retrieved chunks are relevant to the question.
- **Context Recall:** Checks whether retrieval contains enough information to produce the expected answer.
- **Faithfulness:** Evaluates whether generated claims are supported by retrieved context.
- **Answer Relevancy:** Checks whether the generated answer addresses the question.
- **Answer Correctness:** Compares the generated answer with the expected ground truth.

**Technology:** Python, Qdrant Cloud, Sentence Transformers, Groq, and `openai/gpt-oss-120b`.

The evaluation script runs a collection of predefined questions through the RAG pipeline, calculates scores for each metric, and prints a final evaluation summary.

**Run the evaluation:**

```bash
python rag-evaluation/rag_evaluation.py
```

See [rag-evaluation/README.md](RAG-Evaluation/README.md) for detailed explanations of all five metrics, setup instructions, evaluation architecture, scoring interpretation, and implementation limitations.

**Note:** The evaluation script uses the root-level `knowledge.json`. Make sure the golden dataset's expected answers match the actual knowledge documents before interpreting the scores.

[Read the RAG Evaluation article on Medium](https://medium.com/@jawadsher/understanding-rag-evaluation-a-deep-dive-into-the-5-essential-metrics-c31a797b1aba)


## Author

**Jawad Sher**

Full Stack Developer | Exploring AI Engineering

- GitHub: [JawadSher](https://github.com/JawadSher)
- Portfolio: [jawadsher.github.io](https://jawadsher.github.io)
- Medium: [@jawadsher](https://medium.com/@jawadsher)

---

Built as a hands-on learning project to understand RAG, embeddings, vector databases, and modern retrieval techniques.
