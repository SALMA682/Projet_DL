# Filename: api.py
"""
Complete EMSI AI Platform API for FastAPI + Flutter
- Pneumonia classification
- Chatbot (Ollama + RAG + prompts)
- RAG PDF upload/query
- Agent multi-step execution
- MCP tools
- Fine-tuning placeholders
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime
import os
import io
import json
import traceback
import requests
from PIL import Image
import numpy as np
import PyPDF2

# Optional heavy imports
try:
    import keras
except Exception:
    keras = None

try:
    import chromadb
    from chromadb import Client
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer
    EMBEDDING_AVAILABLE = True
except Exception:
    chromadb = None
    Client = None
    Settings = None
    SentenceTransformer = None
    EMBEDDING_AVAILABLE = False

# ---- Globals ----
app = FastAPI(title="EMSI AI Platform API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pneumonia
model = None
class_names = ["Normal", "Pneumonia"]

# Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"

# RAG / Chroma
CHROMA_DIR = "./chroma_db"
CHROMA_COLLECTION = "documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_chroma_client = None
_chroma_collection = None
_embed_model = None

# Storage
documents_storage: Dict[str, Dict[str, Any]] = {}
fine_tune_storage: Dict[str, Any] = {}
prompt_templates: Dict[str, str] = {}

PROMPT_FOLDER = "prompts"
if not os.path.exists(PROMPT_FOLDER):
    os.makedirs(PROMPT_FOLDER)

# ----------------- Pydantic Models -----------------
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 512
    top_k: int = 40
    top_p: float = 0.9
    system_prompt: Optional[str] = "Tu es un assistant IA utile et amical."
    prompt_template: Optional[str] = None
    use_rag: bool = False
    document_ids: Optional[List[str]] = []

class RAGRequest(BaseModel):
    query: str
    document_ids: Optional[List[str]] = []
    chat_history: Optional[List[ChatMessage]] = []

class AgentRequest(BaseModel):
    task: str
    role: str = "Assistant Général"
    max_iterations: int = 3
    show_reasoning: bool = True
    use_rag: bool = False
    document_ids: Optional[List[str]] = []

class MCPToolCall(BaseModel):
    tool_name: str
    parameters: Dict[str, Any]

# ----------------- Helpers -----------------
def call_ollama(messages: list, temperature: float = 0.7, max_tokens: int = 512, top_k: int = 40, top_p: float = 0.9) -> str:
    payload = {
        "model": "gemma2:2b",
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_k": top_k,
            "top_p": top_p
        }
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")

def init_chroma_and_embeddings():
    global _chroma_client, _chroma_collection, _embed_model
    if not EMBEDDING_AVAILABLE:
        return
    if _chroma_client is None:
        settings = Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_DIR)
        _chroma_client = Client(settings)
        _chroma_collection = _chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

def extract_pdf_text(pdf_bytes: bytes) -> tuple:
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for p in reader.pages:
            page_text = p.extract_text() or ""
            text += page_text + "\n"
        return text, len(reader.pages)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading PDF: {str(e)}")

def get_prompt_template(name: Optional[str]) -> str:
    return prompt_templates.get(name, name) if name else "Tu es un assistant IA utile et amical."

def is_task_complete(response: str) -> bool:
    indicators = ["conclusion", "en résumé", "pour conclure", "finalement", "tâche complétée", "résultat final"]
    rlow = response.lower()
    return any(i in rlow for i in indicators)

def load_prompt_templates():
    global prompt_templates
    prompt_templates = {}
    for fname in os.listdir(PROMPT_FOLDER):
        path = os.path.join(PROMPT_FOLDER, fname)
        try:
            if fname.endswith(".md"):
                with open(path, "r", encoding="utf-8") as f:
                    prompt_templates[fname] = f.read()
            elif fname.endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    prompt_templates[fname] = data.get("prompt", data.get("system_prompt", json.dumps(data)))
        except:
            continue

# ----------------- Startup -----------------
@app.on_event("startup")
async def startup_event():
    load_prompt_templates()
    try:
        init_chroma_and_embeddings()
    except Exception as e:
        print("Chroma/Embeddings unavailable:", e)

    global model
    try:
        if keras:
            model = keras.models.load_model('./model/pneumonia_classifier.h5')
            print("✅ Pneumonia model loaded successfully")
    except Exception as e:
        print("⚠️ Pneumonia model not loaded:", e)

# ----------------- Pneumonia endpoint -----------------
@app.post("/classify-pneumonia")
async def predict_pneumonia(file: UploadFile = File(...)):
    if not model:
        raise HTTPException(status_code=503, detail="Pneumonia model not loaded")
    try:
        image = Image.open(file.file).convert("RGB")
        image = image.resize((224,224))
        img_array = np.expand_dims(np.array(image)/255.0, axis=0)
        preds = model.predict(img_array)
        pred_index = int(np.argmax(preds[0]))
        label = class_names[pred_index] if class_names else str(pred_index)
        confidence = float(preds[0][pred_index])
        return {"success": True, "prediction": label, "confidence": confidence}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ----------------- Chatbot -----------------
@app.post("/chat")
async def chat(request: ChatRequest):
    system_prompt = get_prompt_template(request.prompt_template) if request.prompt_template else request.system_prompt
    if request.use_rag and request.document_ids:
        context_docs = [documents_storage[d] for d in request.document_ids if d in documents_storage]
        rag_context = "\n\n".join([f"{d['filename']}:\n{d['content'][:1500]}..." for d in context_docs])
        system_prompt += f"\n\nContexte des documents:\n{rag_context[:4000]}"
    messages = [{"role": "system", "content": system_prompt}]
    for m in request.messages:
        messages.append({"role": m.role, "content": m.content})
    resp = call_ollama(messages, request.temperature, request.max_tokens, request.top_k, request.top_p)
    return {"success": True, "response": resp, "model": "gemma2:2b"}

# ----------------- RAG Endpoints -----------------
@app.post("/rag/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="File must be PDF")
    contents = await file.read()
    text, num_pages = extract_pdf_text(contents)
    doc_id = f"doc_{int(datetime.utcnow().timestamp()*1000)}"
    documents_storage[doc_id] = {"id": doc_id, "filename": file.filename, "content": text, "pages": num_pages, "uploaded_at": datetime.utcnow().isoformat()}
    if EMBEDDING_AVAILABLE:
        try:
            init_chroma_and_embeddings()
            chunk_size = 1500
            chunks = [text[i:i+chunk_size] for i in range(0,len(text),chunk_size)]
            ids = [f"{doc_id}_c{i}" for i in range(len(chunks))]
            metas = [{"doc_id": doc_id, "filename": file.filename, "chunk_index": i} for i in range(len(chunks))]
            _chroma_collection.add(documents=chunks, metadatas=metas, ids=ids)
        except Exception as e:
            print("Chroma indexing failed:", e)
    return {"success": True, "document_id": doc_id, "filename": file.filename, "pages": num_pages}

@app.get("/rag/documents")
async def list_documents():
    docs = [{"id": d["id"], "filename": d["filename"], "pages": d["pages"], "uploaded_at": d["uploaded_at"]} for d in documents_storage.values()]
    return {"success": True, "documents": docs, "total": len(docs)}

# ----------------- Agent -----------------
@app.post("/agent-task")
async def agent_task(request: AgentRequest):
    steps = []
    final_response = ""
    for i in range(request.max_iterations):
        prompt = f"Tâche: {request.task}, itération {i+1}"
        if request.use_rag and request.document_ids:
            ctx = "\n".join([documents_storage[d]["content"][:1000] for d in request.document_ids if d in documents_storage])
            prompt += f"\nContexte:\n{ctx}"
        messages = [{"role":"system","content":"Agent AI"}, {"role":"user","content":prompt}]
        step_resp = call_ollama(messages)
        steps.append({"iteration": i+1, "reasoning": step_resp, "timestamp": datetime.utcnow().isoformat()})
        if is_task_complete(step_resp):
            final_response = step_resp
            break
        final_response = step_resp
    return {"success": True, "final_response": final_response, "steps": steps, "total_steps": len(steps)}

# ----------------- MCP tools -----------------
@app.get("/mcp/tools")
async def list_mcp_tools():
    tools = [
        {"name": "calculator", "description": "Evaluate math", "parameters":["expression"]},
        {"name": "web_search", "description":"Search web", "parameters":["query"]},
        {"name": "rag_search", "description":"Query RAG", "parameters":["query","document_ids"]},
    ]
    return {"success": True, "tools": tools}

@app.post("/mcp/execute")
async def execute_mcp_tool(request: MCPToolCall):
    try:
        if request.tool_name=="calculator":
            expr = request.parameters.get("expression","0")
            result = eval(expr, {"__builtins__":{}})
            return {"success": True, "result": result}
        elif request.tool_name=="web_search":
            q = request.parameters.get("query","")
            return {"success": True, "result": f"Search results: {q}"}
        elif request.tool_name=="rag_search":
            q = request.parameters.get("query","")
            doc_ids = request.parameters.get("document_ids", None)
            if not EMBEDDING_AVAILABLE:
                raise HTTPException(status_code=503, detail="Chroma unavailable")
            init_chroma_and_embeddings()
            where_filter = {"doc_id":{"$in": doc_ids}} if doc_ids else {}
            res = _chroma_collection.query(query_texts=[q], n_results=3, where=where_filter)
            hits = [{"text": t, "meta": m} for t,m in zip(res.get("documents",[[]])[0], res.get("metadatas",[[]])[0])]
            return {"success": True, "hits": hits}
        else:
            raise HTTPException(status_code=404, detail="Tool not found")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ----------------- Health -----------------
@app.get("/health")
async def health():
    return {"status":"healthy","pneumonia_loaded": model is not None, "ollama": check_ollama_connection()}

def check_ollama_connection():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code==200
    except:
        return False

# ----------------- Root -----------------
@app.get("/")
async def root():
    return {"message":"EMSI AI Platform API running", "version":"2.0.0"}

# ----------------- Run -----------------
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
