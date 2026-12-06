import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, PayloadSchemaType, FieldCondition, MatchValue, MatchAny
from sentence_transformers import SentenceTransformer
from groq import Groq
import json

# Load environment variables from .env file
load_dotenv()

# Qdrant and Groq API configuration
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not loaded")

# Sentence transformer model for generating embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Groq LLM client
client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-120b"

# Qdrant client instance
client_qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY
)  

if(client_qdrant): print("Qdrant connected")

COLLECTION_NAME = "Knowledge"
EMBEDDING_SIZE = 384

# Recreate the collection if it already exists
if client_qdrant.collection_exists(COLLECTION_NAME):
    print("Previous Collection deleted: ", COLLECTION_NAME)
    client_qdrant.delete_collection(COLLECTION_NAME)

# Create Qdrant collection with cosine distance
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

# Create a payload index on the category field for filtered searches
client_qdrant.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD
)

# Load documents from knowledge.json
knowledge_path = Path(__file__).with_name("knowledge.json")
with knowledge_path.open("r", encoding="utf-8") as f:
    documents = json.load(f)

print(f"Loaded {len(documents)} documents")

# Extract text fields and generate embeddings
text = [document["text"] for document in documents]
embeddings = embedding_model.encode(text)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")

# Build PointStruct objects for upserting into Qdrant
points = []

for i in range(len(documents)):

    point = PointStruct(
        id=i + 1,

        vector=embeddings[i],

        payload=documents[i]
    )

    points.append(point)


# Upsert all points into the Qdrant collection
client_qdrant.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"Uploaded {len(points)} documents to Qdrant!")

# Search Qdrant for similar vectors without any filter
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

# Search Qdrant for similar vectors with an optional filter
def search_with_filter(query, query_filter=None, top_k=3):

    query_vector = embedding_model.encode(query).tolist()

    results = client_qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter,
    ).points

    return results

# Filter to match documents in the probation category
probation_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="probation")
        )
    ]
)


# Ask the Groq LLM to answer a question using only the provided context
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


# Main execution: take user input, search, and generate an answer
query = input("Ask me any thing...: ")

results = search_with_filter(query, probation_filter, top_k=1)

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
