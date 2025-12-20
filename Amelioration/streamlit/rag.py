import streamlit as st
import requests
import PyPDF2
import io
from typing import List

def show():
    st.header("📚 RAG System - Retrieval Augmented Generation")
    st.markdown("Téléchargez des PDFs et posez des questions sur leur contenu")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📄 Gestion des documents")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Télécharger des PDFs",
            type=['pdf'],
            accept_multiple_files=True,
            help="Vous pouvez télécharger plusieurs fichiers PDF"
        )
        
        # Initialize document store
        if "rag_documents" not in st.session_state:
            st.session_state.rag_documents = []
        
        if uploaded_files:
            if st.button("📥 Charger les documents", type="primary"):
                with st.spinner("Extraction du texte..."):
                    st.session_state.rag_documents = []
                    
                    for uploaded_file in uploaded_files:
                        try:
                            # Extract text from PDF
                            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
                            text = ""
                            for page in pdf_reader.pages:
                                text += page.extract_text() + "\n"
                            
                            st.session_state.rag_documents.append({
                                "filename": uploaded_file.name,
                                "content": text,
                                "pages": len(pdf_reader.pages)
                            })
                        except Exception as e:
                            st.error(f"Erreur lors de la lecture de {uploaded_file.name}: {str(e)}")
                    
                    st.success(f"✅ {len(st.session_state.rag_documents)} document(s) chargé(s)!")
                    st.rerun()
        
        # Display loaded documents
        if st.session_state.rag_documents:
            st.divider()
            st.subheader("📚 Documents chargés")
            
            for i, doc in enumerate(st.session_state.rag_documents):
                with st.expander(f"📄 {doc['filename']}"):
                    st.write(f"**Pages:** {doc['pages']}")
                    st.write(f"**Caractères:** {len(doc['content'])}")
                    st.text_area(
                        "Aperçu",
                        doc['content'][:500] + "...",
                        height=100,
                        disabled=True
                    )
            
            if st.button("🗑️ Supprimer tous les documents", use_container_width=True):
                st.session_state.rag_documents = []
                st.session_state.rag_messages = []
                st.rerun()
    
    with col2:
        st.subheader("💬 Chat avec vos documents")
        
        if not st.session_state.rag_documents:
            st.info("""
            👈 **Commencez par télécharger des documents PDF**
            
            Une fois vos documents chargés, vous pourrez:
            - Poser des questions sur leur contenu
            - Obtenir des réponses basées sur vos documents
            - Recevoir des citations et références
            """)
        else:
            # Initialize chat history
            if "rag_messages" not in st.session_state:
                st.session_state.rag_messages = []
            
            # Display chat messages
            for message in st.session_state.rag_messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Posez une question sur vos documents..."):
                # Add user message
                st.session_state.rag_messages.append({"role": "user", "content": prompt})
                
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Get RAG response
                with st.chat_message("assistant"):
                    with st.spinner("Recherche dans les documents..."):
                        response = get_rag_response(
                            prompt,
                            st.session_state.rag_documents,
                            st.session_state.rag_messages[:-1]
                        )
                        st.markdown(response)
                
                # Add assistant response
                st.session_state.rag_messages.append({"role": "assistant", "content": response})
            
            # Clear chat button
            if st.session_state.rag_messages:
                if st.button("🗑️ Effacer la conversation"):
                    st.session_state.rag_messages = []
                    st.rerun()

def get_rag_response(query: str, documents: List[dict], chat_history: List[dict]) -> str:
    """Generate RAG response using Ollama"""
    
    # Combine all document content
    context = "\n\n".join([
        f"Document: {doc['filename']}\n{doc['content']}"
        for doc in documents
    ])
    
    # Limit context size (approximate)
    max_context_chars = 8000
    if len(context) > max_context_chars:
        context = context[:max_context_chars] + "...\n[Contenu tronqué]"
    
    # Create prompt with context
    system_prompt = f"""Tu es un assistant qui répond aux questions en te basant UNIQUEMENT sur les documents fournis.

Documents disponibles:
{context}

Instructions:
- Réponds en te basant uniquement sur les informations des documents
- Si l'information n'est pas dans les documents, dis-le clairement
- Cite le nom du document quand tu utilises une information
- Sois précis et concis
"""
    
    # Prepare messages
    messages = [{"role": "system", "content": system_prompt}]
    
    for msg in chat_history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    messages.append({"role": "user", "content": query})
    
    # Call Ollama
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": "gemma2:2b",
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.3,  # Lower temperature for factual responses
            "num_predict": 1024
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "❌ Erreur: Impossible de se connecter à Ollama. Vérifiez que Ollama est en cours d'exécution."
    except Exception as e:
        return f"❌ Erreur: {str(e)}"