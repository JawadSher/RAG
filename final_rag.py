import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer
import sys


load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY is not loaded")

client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-120b"

def cosin_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Employees must arrive at the office by 9:00 AM from Monday to Friday.",

    "Employees are allowed to take 20 days of paid annual leave per year.",

    "Employees can work from home two days per week with manager approval.",

    "The company provides 30 minutes for lunch breaks.",

    "Employees must inform their manager at least one day before taking planned leave.",

    "The company pays salaries on the last working day of every month.",

    "New employees must complete a three-month probation period.",

    "Employees are required to maintain professional behavior and respect their colleagues.",

    "The company provides health insurance to all permanent employees.",

    "Employees must not share confidential company information with unauthorized people.",

    "Working hours are from 9:00 AM to 5:00 PM.",

    "Employees who arrive late more than three times in a month may receive a warning."
]

embeddings = embedding_model.encode(documents)

print("Embedding Size: ", sys.getsizeof(embedding_model))

def retrieve(query_embeddings):
    scores = []
    for i, d_embedding in enumerate(embeddings):
        score = cosin_similarity(query_embeddings, d_embedding)
        scores.append((score, documents[i]))
    
    scores.sort(reverse=True)
    return scores[0]

def LLM(user_prompt, context):
    sys_prompt = f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}"""

    system_message = {
        "role": "system",
        "content": sys_prompt
    }

    message = {
        "role": "user",
        "content": user_prompt
    }

    messages = [system_message, message]
    res = client.chat.completions.create(model=MODEL, messages=messages)

    return res.choices[0].message.content

prompt = input("Ask me anything...: ")
query_embedding = embedding_model.encode(prompt)
score, context = retrieve(query_embedding)

message = LLM(prompt, context)
print(message)


