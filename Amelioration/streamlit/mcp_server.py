import chromadb
from mcp.server.fastmcp import FastMCP

# ---------------------------
# 1. Init ChromaDB
# ---------------------------
# Client persistant
chroma = chromadb.PersistentClient()
collection = chroma.get_or_create_collection(name="documents")

# ---------------------------
# 2. Init FastMCP
# ---------------------------
server = FastMCP("rag_local_server")

# ---------------------------
# 3. Définition des outils
# ---------------------------

# Ajouter un document
@server.tool()
def add_document(text: str):
    # Récupère le nombre actuel de documents pour créer un ID unique
    num_docs = len(collection.get().get("documents", []))
    collection.add(
        documents=[text],
        ids=[str(num_docs + 1)]
    )
    return {"status": "added", "text": text}

# RAG query (simulé ici sans modèle externe)
@server.tool()
def rag_query(query: str):
    # Recherche dans ChromaDB
    results = collection.query(query_texts=[query], n_results=3)
    docs = results.get("documents", [[]])
    context = "\n".join(docs[0]) if docs else ""
    
    # Ici on simule la réponse sans modèle externe
    answer = f"Réponse simulée pour la question: {query}\nContexte: {context}"
    return {"answer": answer, "context_used": context}

# Chatbot simple (réponse simulée)
@server.tool()
def chatbot(prompt: str):
    # Réponse simulée
    response = f"Chatbot dit: {prompt[::-1]}"  # juste un exemple
    return {"answer": response}

