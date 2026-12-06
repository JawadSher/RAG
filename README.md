# RAG FROM SCRATCH WITH PYTHON

A beginner-friendly journey into **Retrieval-Augmented Generation (RAG)** using Python, Groq, Sentence Transformers, and Vector Databases.

This project explores how to connect an LLM with external knowledge without retraining or fine-tuning the model whenever data changes.

It starts with basic keyword-based retrieval, progresses to manually implemented semantic search, and finally introduces **Qdrant** for vector storage and retrieval.

## What You'll Learn

- What is Retrieval-Augmented Generation (RAG)?
- Why do LLMs need external knowledge?
- Limitations of keyword-based retrieval.
- Understanding embeddings and vector representations.
- Measuring semantic similarity using Cosine Similarity.
- Building a RAG pipeline manually.
- Storing and retrieving embeddings using Qdrant.
- Connecting retrieved context with an LLM.
- Generating context-aware answers using Groq.

## Project Structure

```text
RAG/
│
├── initial_rag.py
├── embeddings.py
├── final_rag.py
├── qdrant.py
│
├── knowledge.txt
├── .env
├── .gitignore
└── README.md
```

## Implementation Stages

### 1. Initial Approach: Keyword-Based Retrieval

**File:** `initial_rag.py`

Start with a simple company knowledge base containing information about an imaginary company called TechNova Solutions.

The retrieval mechanism uses hardcoded `if/else` statements to find information based on specific keywords.

**The problem:** It only works when users include the expected keywords in their questions.

This demonstrates why hardcoded keyword matching is not a scalable approach for semantic retrieval.

### 2. Understanding Embeddings and Cosine Similarity

**File:** `embeddings.py`

Introduce Sentence Transformers to convert sentences into numerical vectors called embeddings.

**Embedding Model:** `all-MiniLM-L6-v2`

Then calculate cosine similarity to compare the semantic meaning of different sentences.

Example:

```python
text_1 = "The sky in night is dark"
text_2 = "The darkness in night looks awesome."
text_3 = "RAG is not what you think"
```

Related sentences produce higher similarity scores, while unrelated sentences produce lower scores.

This introduces the foundation of semantic search.

### 3. Manual RAG Implementation

**File:** `final_rag.py`

Build a complete RAG pipeline without using a dedicated vector database.

The implementation:

1. Creates a company knowledge base.
2. Generates embeddings for documents.
3. Converts the user's question into an embedding.
4. Calculates cosine similarity.
5. Retrieves the most relevant document.
6. Passes the retrieved context to the LLM.
7. Generates an answer based on the provided information.

This implementation helps understand what happens behind the scenes in a RAG system.

### 4. RAG with Qdrant

**File:** `qdrant.py`

Now replace manual vector storage and similarity search with **Qdrant**, a vector database designed for storing and searching embeddings.

Instead of manually calculating cosine similarity across document embeddings, Qdrant handles vector storage and similarity search.

**Implementation Workflow:**

1. Connect to Qdrant Cloud.
2. Create a vector collection.
3. Load documents from `knowledge.txt`.
4. Generate embeddings using Sentence Transformers.
5. Store embeddings and document text in Qdrant.
6. Convert the user's question into an embedding.
7. Search Qdrant for the most similar vectors.
8. Retrieve the relevant document context.
9. Send the context and question to Groq.
10. Generate the final answer.

**Qdrant Configuration:**

| Configuration | Value |
|---|---|
| Vector Database | Qdrant Cloud |
| Collection | Knowledge |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Dimensions | 384 |
| Distance Metric | Cosine Similarity |
| Retrieval | Top-K Search |
| LLM Provider | Groq |
| Language Model | GPT-OSS 120B |

## Manual RAG vs Qdrant RAG

| Feature | Manual RAG | Qdrant RAG |
|---|---|---|
| Embeddings | Sentence Transformers | Sentence Transformers |
| Vector Storage | Python data structures | Qdrant |
| Similarity Search | Manual Cosine Similarity | Qdrant Search |
| Retrieval | Manual implementation | Vector database |
| LLM | Groq | Groq |

Both approaches follow the same fundamental RAG architecture. The main difference is how vectors are stored and retrieved.

## How RAG Works

```text
          USER QUESTION
                |
                v
        Generate Embedding
                |
                v
         Vector Search
                |
                v
       Retrieve Relevant
           Documents
                |
                v
        Retrieved Context
                |
                v
         LLM + Context
                |
                v
          FINAL ANSWER
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Groq | LLM API integration |
| GPT-OSS 120B | Language model |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Vector operations |
| Qdrant | Vector database |
| qdrant-client | Qdrant Python SDK |
| python-dotenv | Environment variable management |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/JawadSher/RAG.git

cd RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv day1
```

Activate on Windows:

```powershell
.\day1\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install groq python-dotenv numpy sentence-transformers qdrant-client
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

For manual RAG:

```env
GROQ_API_KEY=your_groq_api_key
```

For Qdrant RAG, also configure:

```env
QDRANT_URL=your_qdrant_cluster_url
QDRANT_API_KEY=your_qdrant_api_key
```

Get your Groq API key from [Groq Console](https://console.groq.com/).

Create a Qdrant Cloud cluster and obtain your credentials from [Qdrant Cloud](https://cloud.qdrant.io/).

**Important:** Never commit your `.env` file or expose your API keys on GitHub.

### 5. Run the Implementations

Explore the different stages:

**Keyword-Based Retrieval**

```bash
python initial_rag.py
```

**Embeddings and Cosine Similarity**

```bash
python embeddings.py
```

**Manual RAG Implementation**

```bash
python final_rag.py
```

**RAG with Qdrant**

```bash
python qdrant.py
```

Note: The first execution of Sentence Transformers may download the embedding model. Subsequent executions can use the locally cached model.

## Current Limitations

This is a learning project focused on understanding the fundamentals of RAG.

Some areas for future improvements:

- Document chunking and metadata management.
- Similarity score thresholds.
- Better retrieval strategies.
- Hybrid search (keyword + semantic search).
- Reranking retrieved documents.
- Handling larger knowledge bases.
- Improving retrieval accuracy.

## Learning Resources

- **Medium Article:** [RAG Is Simpler Than You Think: Build Your First RAG System with Python](https://medium.com/@jawadsher/rag-is-simpler-than-you-think-build-your-first-rag-system-with-python-8b621ce88910)
- **GitHub Repository:** [JawadSher/RAG](https://github.com/JawadSher/RAG)

## Author

**Jawad Sher**

Full Stack Developer | Exploring AI Engineering

- GitHub: [@JawadSher](https://github.com/JawadSher)
- Portfolio: [jawadsher.github.io](https://jawadsher.github.io)
- Medium: [@jawadsher](https://medium.com/@jawadsher)

---

If you find this project useful, consider giving it a ⭐ on GitHub.

**Keep building. Keep learning.**
