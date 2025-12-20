import streamlit as st

def show():
    st.title("🏠 Bienvenue sur EMSI AI Platform")
    
    # Introduction
    st.markdown("""
    ### 👋 Plateforme complète d'Intelligence Artificielle
    
    Cette application combine plusieurs technologies d'IA de pointe pour vous offrir 
    une expérience complète et interactive.
    """)
    
    # Features grid
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🫁 Pneumonia Classifier</h3>
            <p>Classification automatique de radiographies thoraciques pour détecter la pneumonie</p>
            <ul>
                <li>Upload d'images X-ray</li>
                <li>Modèle CNN Keras</li>
                <li>Score de confiance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>📚 RAG System</h3>
            <p>Retrieval Augmented Generation avec vos documents PDF</p>
            <ul>
                <li>Upload de PDFs multiples</li>
                <li>Extraction de texte</li>
                <li>Q&A contextualisé</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🔌 MCP Server</h3>
            <p>Model Context Protocol Server pour outils intégrés</p>
            <ul>
                <li>Gestion des outils</li>
                <li>Intégration LLM</li>
                <li>API RESTful</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>💬 Chatbot</h3>
            <p>Assistant conversationnel avec prompt engineering</p>
            <ul>
                <li>Powered by Gemma 2:2b</li>
                <li>Paramètres ajustables</li>
                <li>Historique complet</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🤖 Agent AI</h3>
            <p>Agent autonome avec raisonnement multi-étapes</p>
            <ul>
                <li>Décomposition de tâches</li>
                <li>Raisonnement structuré</li>
                <li>Auto-correction</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>📡 MCP Client</h3>
            <p>Client pour interagir avec les outils MCP</p>
            <ul>
                <li>Appels d'outils</li>
                <li>Tests interactifs</li>
                <li>Monitoring</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick start guide
    st.markdown("### 🚀 Démarrage rapide")
    
    tabs = st.tabs(["📋 Prérequis", "⚙️ Configuration", "🎯 Utilisation"])
    
    with tabs[0]:
        st.markdown("""
        #### Prérequis nécessaires:
        
        1. **Ollama** installé et en cours d'exécution
           ```bash
           ollama serve
           ```
        
        2. **Modèle Gemma 2:2b** téléchargé
           ```bash
           ollama pull gemma2:2b
           ```
        
        3. **Python 3.9+** avec les dépendances installées
           ```bash
           pip install -r requirements.txt
           ```
        
        4. **Modèle de pneumonie** placé dans `model/`
           - pneumonia_classifier.h5
           - labels.txt
        """)
    
    with tabs[1]:
        st.markdown("""
        #### Configuration du système:
        
        **Structure des fichiers:**
        ```
        Amelioration/streamlit/
        ├── main.py
        ├── home.py
        ├── pneumonia_classifier.py
        ├── chatbot.py
        ├── rag_system.py
        ├── ai_agent.py
        ├── mcp_server.py
        ├── mcp_client.py
        ├── requirements.txt
        └── model/
            ├── pneumonia_classifier.h5
            └── labels.txt
        ```
        
        **Ports utilisés:**
        - Streamlit: `8501`
        - Ollama: `11434`
        - MCP Server: `8080` (interne)
        """)
    
    with tabs[2]:
        st.markdown("""
        #### Comment utiliser:
        
        1. **Sélectionner un module** dans la sidebar
        
        2. **Pneumonia Classifier:**
           - Télécharger une image X-ray
           - Cliquer sur "Analyser"
           - Voir les résultats
        
        3. **Chatbot:**
           - Ajuster les paramètres
           - Poser vos questions
           - Consulter l'historique
        
        4. **RAG System:**
           - Upload des PDFs
           - Poser des questions
           - Obtenir des réponses avec sources
        
        5. **Agent AI:**
           - Décrire une tâche
           - Choisir un rôle
           - Lancer l'exécution
        
        6. **MCP Server/Client:**
           - Gérer les outils disponibles
           - Tester les intégrations
           - Monitor les appels
        """)
    
    st.markdown("---")
    
    # Status indicators
    st.markdown("### 📊 État du système")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Services actifs", "7/7", "100%")
    
    with col2:
        st.metric("Modèles chargés", "2", "Gemma 2 + CNN")
    
    with col3:
        st.metric("Version", "2.0.0", "Streamlit")
    
    # Help section
    st.markdown("---")
    st.markdown("### 💡 Besoin d'aide?")
    
    with st.expander("❓ FAQ"):
        st.markdown("""
        **Q: Ollama ne se connecte pas?**  
        A: Vérifiez qu'Ollama est lancé avec `ollama serve` et accessible sur le port 11434.
        
        **Q: Le modèle de pneumonie ne charge pas?**  
        A: Assurez-vous que les fichiers sont dans le dossier `model/` et que Keras est installé.
        
        **Q: Les PDFs ne s'upload pas?**  
        A: Vérifiez la taille du fichier (max 16MB) et que PyPDF2 est installé.
        
        **Q: L'agent AI ne répond pas?**  
        A: Vérifiez la connexion Ollama et augmentez le timeout si nécessaire.
        """)
    
    with st.expander("📚 Documentation"):
        st.markdown("""
        Pour plus d'informations, consultez:
        - [Documentation Streamlit](https://docs.streamlit.io)
        - [Documentation Ollama](https://ollama.ai)
        - [Model Context Protocol](https://modelcontextprotocol.io)
        - README.md du projet
        """)
    
    # Footer note
    st.info("""
    💡 **Note:** Cette version Streamlit est conçue pour une utilisation locale et des tests.  
    Pour une intégration mobile, utilisez le projet FastAPI séparé.
    """)