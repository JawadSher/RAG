import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY is not loaded")

client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-120b"

# step 1
knowledge_base = {
    "company": "TechNova Solutions",
    "founded": "2018",
    "location": "San Francisco, USA",
    "ceo": "James Anderson",
    "employees": 150,
    "services": "Web Development, AI Engineering, Mobile Apps",
    "product": "NovaAI - An AI-powered chatbot for businesses.",
    "mission": "Making businesses smarter through technology."
}

# step 2 retreieval
def retrieve_info(question):
    question = question.lower()

    if "company" in question:
        return knowledge_base["company"]
    elif "founded" in question:
        return knowledge_base["founded"]
    elif "location" in question:
        return knowledge_base["location"]
    elif "ceo" in question:
        return knowledge_base["ceo"]
    elif "employees" in question:
        return knowledge_base["employees"]
    elif "services" in question:
        return knowledge_base["services"]
    elif "product" in question:
        return knowledge_base["product"]
    elif "mission" in question:
        return knowledge_base["mission"]
    else:
        return None

def ask_llm(question):
    context=retrieve_info(question)
    sys_prompt=f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}, if the context is empty that means the there is no data matched in our knowledge base so return message like i dont know or more better answer."""

    system_message={
        "role": "system",
        "content": sys_prompt
    }
    message={
        "role": "user",
        "content": question
    }

    messages=[system_message, message]

    response=client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    
    answer=response.choices[0].message.content
    return answer


question = input("Ask me any thing...: ")

print(ask_llm(question))