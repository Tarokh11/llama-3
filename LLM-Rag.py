import os
import requests
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fastapi import FastAPI
from pydantic import BaseModel


# تنظیمات Cloudflare

API_TOKEN = "ps3ix3wG7H4PaRQhNIi7A8Ds1jh-2gMx2imbxV7b"
ACCOUNT_ID = "319fd081074d3f57e6479ae3c34e4505"

BASE_URL = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run"
HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json"
}


app = FastAPI()

class Question(BaseModel):
    query: str




text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)



# تابع امبدینگ

def embed_text(text):
    url = f"{BASE_URL}/@cf/baai/bge-base-en-v1.5"
    payload = {"text": text}
    r = requests.post(url, headers=HEADERS, json=payload)

    if r.status_code != 200:
        print("Embedding error:", r.text)
        return None

    data = r.json()


    try:
        embedding = r.json()["result"]["data"][0]
        return embedding
    except Exception as e:
        print("JSON Parse Error:", data)
        return None
    




# دیتابیس / کالکشن

client = chromadb.PersistentClient(path="./cf_rag_db")

collection = client.get_or_create_collection(
    name="company_docs",
    metadata={"hnsw:space": "cosine"}
)




# خواندن اسناد

def load_documents(folder="docs"):
    docs = []
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        with open(path, "r", encoding="utf-8") as f:
            docs.append((name, f.read()))
    return docs







# افزودن اسناد به صورت CHUNK

print(">>> بارگذاری اسناد…")
docs = load_documents()

for i, (name, text) in enumerate(docs):
    print(f">>> افزودن: {name}")

    # ساخت chunk
    chunks = text_splitter.split_text(text)
    print(f"    {len(chunks)} chunk تولید شد.")

    # اضافه‌کردن chunkها
    for j, chunk in enumerate(chunks):
        emb = embed_text(chunk)
        
        if emb is None:
            print("   خطا در امبدینگ. رد شد.")
            continue

        collection.add(
            ids=[f"{i}-{j}"],
            documents=[chunk],
            embeddings=[emb],
            metadatas=[{"title": name, "chunk": j}]
        )

print(">>> تمام شد!")




# تابع چت Cloudflare

def ask_llm(prompt):
    url = f"{BASE_URL}/@cf/meta/llama-3.1-8b-instruct"
    payload = {
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    r = requests.post(url, headers=HEADERS, json=payload)
    return r.json()["result"]["response"]




# تابع پرسش RAG

def ask_question(query):
    print(">>> امبدینگ پرسش…")
    query_emb = embed_text(query)

    print(">>> جستجو در Chroma…")
    results = collection.query(query_embeddings=[query_emb], n_results=3)

    context = context = "\n---\n".join(results["documents"][0])

    prompt = f"""
    سوال: {query}

    این اطلاعات مرتبط در دیتابیس:

    {context}

    فقط بر اساس این متن‌ها پاسخ بده.
    """

    print(">>> ارسال به مدل Cloudflare LLM…")
    answer = ask_llm(prompt)

    print("\n===== پاسخ =====\n")
    print(answer)
    print("\n=================\n")

# اجرای تست

ask_question("ساعات کاری شرکت چگونه است؟")


@app.post("/ask")

def ask_api  (  data: Question  ):

    query = data.query 

    query_emb = embed_text(query) 

    results = collection.query(query_embeddings=[query_emb], n_results=3) 

    context = "\n---\n".join(results["documents"][0]) 

    prompt = f"""  

    سوال: {query}

    این اطلاعات مرتبط در دیتابیس:

    {context}

    فقط بر اساس این متن‌ها پاسخ بده.
    """ # 

    answer = ask_llm(prompt)

    return {
        "answer": answer,

        "context": results["documents"][0]
    }
