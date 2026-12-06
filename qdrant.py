import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from groq import Groq


load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not loaded")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-120b"

client_qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY
)  

if(client_qdrant): print("Qdrant connected")

COLLECTION_NAME = "Knowledge"
EMBEDDING_SIZE = 384

if client_qdrant.collection_exists(COLLECTION_NAME):
    print("Previous Collection deleted: ", COLLECTION_NAME)
    client_qdrant.delete_collection(COLLECTION_NAME)

client_qdrant.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE
    )
)

print(f"Created collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")

knowledge_path = Path(__file__).with_name("knowledge.txt")
with knowledge_path.open("r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]


# ["line 1 ", "line2", "line3"....]
print(f"Loaded {len(documents)} documents")

embeddings = embedding_model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")

points = []

for i, embedding in enumerate(embeddings):

    point = PointStruct(
        id=i + 1, #id=1

        vector=embedding.tolist(),

        payload={
            "text": documents[i]
        }
    )

    points.append(point)


client_qdrant.upsert( #upload+insert
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"Uploaded {len(points)} documents to Qdrant!")

def search(query, top_k=3):

    # Convert the question into an embedding
    query_vector = embedding_model.encode(query).tolist()

    # Search Qdrant for similar vectors
    results = client_qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results


def ask_llm(question, context):
    prompt = f"""
    Answer the question using only the information provided below.

    Context:
    {context}

    Question:
    {question}

    If the answer is not present in the context, say:
    "I don't know based on the provided information."
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


query = input("Ask me any thing...: ")

results = search(query, top_k=1)

print("\nSearch results:")

for result in results:
    print(f"Score: {result.score:.3f}")
    print(result.payload["text"])
    print()

# Extract text from the search results
context = "\n".join(
    result.payload["text"]
    for result in results
)


answer = ask_llm(query, context)


print("\nFinal Answer:")
print(answer)
