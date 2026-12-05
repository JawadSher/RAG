import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer


load_dotenv()

def cosin_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

model = SentenceTransformer("all-MiniLM-L6-v2")
text_1 = "The sky in night is dark"
text_2 = "The darkness in night is looks awsome."
text_3 = "Rag is not what you think"

embed_1 = model.encode(text_1)
embed_2 = model.encode(text_2)
embed_3 = model.encode(text_3)

print("The similarity of between Text_1 AND Text_2 : ", cosin_similarity(embed_1, embed_2))

print("The similarity of between Text_2 AND Text_3 : ", cosin_similarity(embed_2, embed_3))