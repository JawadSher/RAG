# RAG from Scratch with Python

A beginner-friendly implementation of **Retrieval-Augmented Generation (RAG)** using Python, Groq, Sentence Transformers, and Cosine Similarity.

This project explores how we can connect an LLM with external knowledge without retraining or fine-tuning the model every time our data changes.

The implementation starts with simple keyword-based retrieval and gradually evolves into a semantic search-based RAG pipeline.

## What You'll Learn

- What is Retrieval-Augmented Generation (RAG)?
- Why do LLMs need external knowledge?
- Limitations of hardcoded keyword-based retrieval.
- What are embeddings and how do they work?
- Understanding vector representations.
- Measuring semantic similarity using Cosine Similarity.
- Retrieving relevant documents using embeddings.
- Connecting retrieved context with an LLM.
- Building a basic RAG pipeline from scratch.

## Project Structure

```text
rag/
│
├── initial_rag.py
├── embeddings.py
├── final_rag.py
│
├── .env
├── .gitignore
└── README.md
```

## Implementation Stages

### 1. Initial Approach: Keyword-Based Retrieval

**File:** [`initial_rag.py`](./initial_rag.py)

We start with a simple company knowledge base containing information about an imaginary company called TechNova Solutions.

The retrieval mechanism uses hardcoded `if/else` statements to find information based on specific keywords.

**The problem:** It only works when users include the expected keywords in their questions.

For example:

```text
Ask me anything...: The TechNova Solution is located in ?

I don't know.
```

However, changing the question to include the keyword `location` produces the expected answer.

This demonstrates why hardcoded keyword matching is not a scalable approach for semantic retrieval.

### 2. Understanding Embeddings and Cosine Similarity

**File:** [`embeddings.py`](./embeddings.py)

In this stage, we introduce Sentence Transformers to convert sentences into numerical vectors called embeddings.

We use the following model:

`all-MiniLM-L6-v2`

Then, we calculate cosine similarity to compare the embeddings of different sentences.

**Example:**

```python
text_1 = "The sky in night is dark"
text_2 = "The darkness in night looks awesome."
text_3 = "RAG is not what you think"
```

**Terminal Output:**

```text
The similarity between Text 1 and Text 2: 0.7179474

The similarity between Text 2 and Text 3: 0.1902404
```

The first pair has a higher similarity score because the sentences express related ideas.

The second pair has a lower score because their meanings are unrelated.

This introduces the foundation of semantic search.

### 3. Complete RAG Implementation

**File:** [`final_rag.py`](./final_rag.py)

Now we combine everything to build our first basic RAG pipeline.

Instead of searching through hardcoded keywords, we:

1. Create a collection of company policy documents.
2. Generate embeddings for all documents.
3. Convert the user's question into an embedding.
4. Calculate cosine similarity between the query and documents.
5. Retrieve the most relevant document.
6. Pass the retrieved context and user's question to the LLM.
7. Generate an answer based on the retrieved information.

**Terminal Output:**

```text
Ask me anything...: office arriving time of employees

Employees must arrive at the office by 9:00 AM
from Monday to Friday.
```

Another example:

```text
Ask me anything...: probation period time frame?

The probation period lasts three months.
```

We successfully moved from keyword-based retrieval to semantic retrieval.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Groq | LLM API integration |
| GPT-OSS 120B | Language model |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Vector operations and cosine similarity |
| python-dotenv | Environment variable management |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

cd YOUR_REPOSITORY
```

### 2. Create a virtual environment

```bash
python -m venv day1
```

Activate it on Windows:

```powershell
.\day1\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install groq python-dotenv numpy sentence-transformers
```

### 4. Configure environment variables

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

**Important:** Never commit your `.env` file or expose your API key on GitHub.

### 5. Run the implementations

Start with the initial keyword-based implementation:

```bash
python initial_rag.py
```

Explore embeddings and cosine similarity:

```bash
python embeddings.py
```

Finally, run the complete basic RAG implementation:

```bash
python final_rag.py
```

*Note: The first execution of Sentence Transformers may download the embedding model. Subsequent executions can use the locally cached model.*

## How RAG Works

The basic architecture implemented in this project:

```text
             USER QUESTION
                   |
                   v
          Generate Embedding
                   |
                   v
          Cosine Similarity
                   |
                   v
          Retrieve Best Match
                   |
                   v
             Retrieved
               Context
                   |
                   v
                  LLM
                   |
                   v
             FINAL ANSWER
```

## Current Limitations

This is a learning project designed to understand the fundamentals of RAG.

The current implementation has some limitations:

- Retrieves only the single highest-scoring document.
- Does not use a similarity threshold.
- Does not implement document chunking.
- Stores embeddings in memory rather than a vector database.
- Does not include advanced retrieval techniques.

These are natural areas for future improvements.

## Learning Resources

**Medium Article:** [RAG Is Simpler Than You Think: Build Your First RAG System with Python](https://medium.com/@jawadsher/rag-is-simpler-than-you-think-build-your-first-rag-system-with-python-8b621ce88910)

## Author

**Jawad Sher**

Full Stack Developer | Exploring AI Engineering

- GitHub: [@JawadSher](https://github.com/JawadSher)
- Portfolio: [jawadsher.github.io](https://jawadsher.github.io)
- Medium: [@jawadsher](https://medium.com/@jawadsher)

---

If you find this project useful for your AI engineering learning journey, consider giving it a ⭐ on GitHub.

**Keep building. Keep learning.**
