import os
import uuid
import requests
from dashscope import TextEmbedding
from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from PyPDF2 import PdfReader
import chromadb

API_KEY = os.environ.get("DASHSCOPE_API_KEY")
if not API_KEY:
    raise ValueError("未设置 DASHSCOPE_API_KEY 环境变量，请通过 -e 参数注入")

app = FastAPI(title="PDF问答RAG", docs_url=None)
@app.get("/static/knife4j/v3/api-docs/swagger-config", include_in_schema=False)
def knife4j_swagger_config():
    return {
        "urls": [{"url": "/openapi.json", "name": "default"}],
        "validatorUrl": "",
    }


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="PDF问答RAG",
        swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui/swagger-ui.css",
    )

client = chromadb.PersistentClient(path=os.environ.get("CHROMA_PATH", "./chroma_db"))
collection = client.get_or_create_collection(name="pdf_demo")

def get_embedding(text):
    resp = TextEmbedding.call(
        model="text-embedding-v3",
        api_key=API_KEY,
        input=text
    )
    return resp["output"]["embeddings"][0]["embedding"]

def parse_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

@app.get("/")
async def home():
    return FileResponse("index.html")

@app.post("/upload")
async def upload_pdf(file: UploadFile):
    content = parse_pdf(file.file)
    chunks = []
    chunk_size = 600
    for i in range(0, len(content), chunk_size):
        chunks.append(content[i:i+chunk_size])
    ids = [f"{uuid.uuid4().hex[:8]}_{i}" for i in range(len(chunks))]
    vectors = [get_embedding(c) for c in chunks]
    collection.add(
        documents=chunks,
        embeddings=vectors,
        ids=ids
    )
    return {"msg": "上传成功，已存入向量库", "chunk数量": len(chunks)}

@app.get("/chat")
async def chat(q: str):
    q_vec = get_embedding(q)
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=3
    )
    context = "\n".join(res["documents"][0])
    prompt = f"""基于下面资料回答问题，只根据资料内容回答：
【资料】
{context}
【问题】
{q}
"""
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    body = {
        "model": "qwen-plus",
        "messages": [{"role":"user", "content": prompt}]
    }
    r = requests.post(url, headers=headers, json=body)
    return r.json()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
