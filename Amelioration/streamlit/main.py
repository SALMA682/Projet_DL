import streamlit as st

# Page configuration
st.set_page_config(
    page_title="EMSI AI Platform - Streamlit",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .feature-card {
        padding: 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown("""
<div class="main-header">
    <h1>🤖 EMSI AI Platform</h1>
    <p>Classification • Chatbot • RAG • Agent AI • MCP Server & Client</p>
</div>
""", unsafe_allow_html=True)

# Sidebar menu
with st.sidebar:
    st.image("https://via.placeholder.com/200x80/667eea/ffffff?text=EMSI+AI", use_column_width=True)
    st.markdown("---")
    
    selected = st.selectbox(
        "🔧 Choisir un module",
        [
            "🏠 Accueil",
            "🫁 Pneumonia Classifier",
            "💬 Chatbot",
            "📚 RAG (PDF)",
            "🤖 Agent AI",
            "🔌 MCP Server",
            "📡 MCP Client"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📊 Architecture")
    st.info("""
    **Projet Streamlit:**
    - Interface utilisateur web
    - MCP Server intégré
    - MCP Client pour outils
    - Connexion locale à Ollama
    
    **Projet FastAPI:**
    - API RESTful complète
    - Prêt pour mobile app
    - Tous les services exposés
    - Documentation auto
    """)
    
    st.markdown("---")
    st.markdown("**Technologies:**")
    st.markdown("• Streamlit • Ollama")
    st.markdown("• MCP Protocol • Gemma 2")

# Route to different modules
if selected == "🏠 Accueil":
    import home
    home.show()
    
elif selected == "🫁 Pneumonia Classifier":
    import pneumonia_classifier
    pneumonia_classifier.show()
    
elif selected == "💬 Chatbot":
    import chatbot
    chatbot.show()
    
elif selected == "📚 RAG (PDF)":
    import rag
    rag.show()
    
elif selected == "🤖 Agent AI":
    import agent_ai
    agent_ai.show()
    
elif selected == "🔌 MCP Server":
    import mcp_server
    mcp_server.show()
    
elif selected == "📡 MCP Client":
    import mcp_client
    mcp_client.show()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>© 2024 EMSI AI Platform | Streamlit Version with MCP Support</p>
</div>
""", unsafe_allow_html=True)