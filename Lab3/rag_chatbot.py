import streamlit as st
import requests
import json
from pathlib import Path
import PyPDF2
from typing import List, Dict
import time

# Page configuration
st.set_page_config(
    page_title="EMSI Chatbot with RAG",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_content" not in st.session_state:
    st.session_state.pdf_content = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = []

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from uploaded PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """Split text into chunks for RAG"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def find_relevant_chunks(query: str, chunks: List[str], top_k: int = 3) -> List[str]:
    """Simple keyword-based retrieval (can be enhanced with embeddings)"""
    query_words = set(query.lower().split())
    scored_chunks = []
    
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words.intersection(chunk_words))
        scored_chunks.append((score, chunk))
    
    scored_chunks.sort(reverse=True, key=lambda x: x[0])
    return [chunk for _, chunk in scored_chunks[:top_k]]

def call_ollama(
    prompt: str,
    model: str = "gemma:2b",
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    context: str = ""
) -> str:
    """Call Ollama API with specified parameters"""
    
    # Build the full prompt with context if available
    full_prompt = prompt
    if context:
        full_prompt = f"Context information:\n{context}\n\nQuestion: {prompt}\n\nAnswer based on the context provided:"
    
    url = "http://localhost:11434/api/generate"
    
    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.ConnectionError:
        return "❌ Error: Cannot connect to Ollama. Make sure Ollama is running (ollama serve)"
    except requests.exceptions.Timeout:
        return "❌ Error: Request timed out. The model might be too slow."
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Main UI
st.title("🤖 EMSI Chatbot with Ollama & RAG")
st.markdown("*Extended Model System Interface with Retrieval-Augmented Generation*")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model = st.selectbox(
        "Model",
        ["gemma:2b", "gemma:7b", "llama2", "mistral", "phi"],
        help="Select the Ollama model to use"
    )
    
    st.divider()
    
    # Temperature slider
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness. Lower = more focused, Higher = more creative"
    )
    
    # Top-k slider
    top_k = st.slider(
        "Top-K",
        min_value=1,
        max_value=100,
        value=40,
        step=1,
        help="Limits vocabulary to top K tokens. Lower = more focused"
    )
    
    # Top-p slider
    top_p = st.slider(
        "Top-P (Nucleus Sampling)",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Cumulative probability cutoff. Lower = more focused"
    )
    
    st.divider()
    
    # PDF Upload for RAG
    st.header("📄 RAG Document")
    uploaded_file = st.file_uploader(
        "Upload PDF for context",
        type=['pdf'],
        help="Upload a PDF document to enable RAG"
    )
    
    if uploaded_file:
        if st.button("Process PDF"):
            with st.spinner("Extracting text from PDF..."):
                text = extract_text_from_pdf(uploaded_file)
                if text:
                    st.session_state.pdf_content = text
                    st.session_state.chunks = chunk_text(text)
                    st.success(f"✅ Processed {len(st.session_state.chunks)} chunks")
    
    # Show RAG status
    if st.session_state.chunks:
        st.info(f"📚 RAG Active: {len(st.session_state.chunks)} chunks loaded")
        if st.button("Clear RAG Data"):
            st.session_state.pdf_content = ""
            st.session_state.chunks = []
            st.rerun()
    
    st.divider()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "context" in message and message["context"]:
            with st.expander("📖 Context Used"):
                st.text(message["context"][:500] + "...")

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Retrieve relevant context if RAG is enabled
            context = ""
            if st.session_state.chunks:
                relevant_chunks = find_relevant_chunks(prompt, st.session_state.chunks)
                context = "\n\n".join(relevant_chunks)
            
            # Call Ollama
            start_time = time.time()
            response = call_ollama(
                prompt=prompt,
                model=model,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                context=context
            )
            elapsed_time = time.time() - start_time
            
            st.markdown(response)
            
            # Show context if used
            if context:
                with st.expander("📖 Context Used"):
                    st.text(context[:500] + "...")
            
            # Show generation time
            st.caption(f"⏱️ Generated in {elapsed_time:.2f}s")
    
    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "context": context if context else None
    })

# Footer
st.divider()
st.markdown("""
### 📋 Instructions:
1. **Install Ollama**: Download from [ollama.ai](https://ollama.ai)
2. **Pull Gemma**: Run `ollama pull gemma:2b` in terminal
3. **Start Ollama**: Run `ollama serve`
4. **Upload PDF** (optional): For RAG-enhanced responses
5. **Adjust parameters**: Use sidebar to tune model behavior

### 🔧 Parameter Guide:
- **Temperature**: Controls creativity (0 = deterministic, 2 = very creative)
- **Top-K**: Number of top tokens to consider (lower = more focused)
- **Top-P**: Cumulative probability threshold (lower = more focused)
""")