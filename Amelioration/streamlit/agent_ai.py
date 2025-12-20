"""
ai_agent.py - Streamlit UI Module for AI Agent
This integrates with your main.py navigation
"""

import streamlit as st
import asyncio
import json
from datetime import datetime
from typing import List, Dict
from AIagent import MedicalAIAgent  # Import the main agent class

def initialize_agent():
    """Initialize the AI Agent once in session state"""
    if "ai_agent" not in st.session_state:
        with st.spinner("🤖 Initialisation de l'Agent AI..."):
            st.session_state.ai_agent = MedicalAIAgent(
                agent_id="medical_assistant",
                ollama_url="http://localhost:11434",
                mcp_server_url="http://localhost:8080",
                model_name="gemma2:2b"
            )
            st.session_state.agent_initialized = True
            st.session_state.agent_messages = []

def process_with_agent(prompt: str, patient_id: str = None, enable_tools: bool = True) -> tuple:
    """Process prompt using AI Agent"""
    agent = st.session_state.ai_agent
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        result = loop.run_until_complete(
            agent.process_message(
                prompt, 
                patient_id=patient_id,
                enable_tools=enable_tools
            )
        )
        
        loop.close()
        return result["response"], result["tool_calls"], result.get("context_used", 0)
    
    except Exception as e:
        return f"❌ Erreur Agent: {str(e)}", [], 0

def show():
    """Main Streamlit UI for AI Agent"""
    
    st.header("🤖 Agent AI avec ChromaDB")
    st.markdown("Agent intelligent avec mémoire persistante et outils MCP")
    
    # Initialize agent
    initialize_agent()
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("⚙️ Configuration Agent")
        
        if st.session_state.get("agent_initialized"):
            st.success("✅ Agent initialisé")
        
        st.markdown("**Modèle:** gemma2:2b")
        st.markdown("**Backend:** Ollama + ChromaDB")
        
        st.divider()
        
        enable_tools = st.checkbox("🔧 Activer outils MCP", value=True)
        show_context = st.checkbox("📚 Afficher contextes", value=True)
        
        st.divider()
        
        # Statistics
        if st.button("📊 Statistiques", use_container_width=True):
            stats = st.session_state.ai_agent.get_statistics()
            st.session_state.show_stats = True
            st.session_state.agent_stats = stats
        
        if st.session_state.get("show_stats"):
            st.markdown("**📈 Stats Agent:**")
            stats = st.session_state.agent_stats
            st.metric("Conversations", stats["total_conversations"])
            st.metric("Outils utilisés", stats["total_tool_calls"])
            st.metric("Contextes médicaux", stats["medical_contexts"])
        
        st.divider()
        
        # Clear buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.agent_messages = []
                st.session_state.ai_agent.clear_conversation_history()
                st.rerun()
        
        with col2:
            if st.button("📥 Export", use_container_width=True):
                conv = st.session_state.ai_agent.export_conversation()
                st.download_button(
                    "💾 Save",
                    data=json.dumps(conv, indent=2, ensure_ascii=False),
                    file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "🧠 Mémoire", "🔧 Outils"])
    
    # ========== TAB 1: CHAT ==========
    with tab1:
        st.subheader("💬 Conversation avec l'Agent")
        
        # Info box
        with st.expander("ℹ️ Capacités de l'Agent", expanded=False):
            st.markdown("""
            **L'agent peut:**
            - 🧠 Se souvenir des conversations précédentes (ChromaDB)
            - 🔍 Rechercher dans la base de connaissances (RAG)
            - 🩺 Analyser des images médicales (pneumonie)
            - 📝 Stocker et récupérer des contextes patients
            - 🤖 Utiliser des outils MCP automatiquement
            
            **Exemples de questions:**
            - "Recherche des informations sur la pneumonie"
            - "Analyse cette radiographie du patient P001"
            - "Quel est l'historique du patient P001?"
            - "Ajoute cette information à la base de connaissances"
            """)
        
        # Patient ID input
        col1, col2 = st.columns([3, 1])
        with col1:
            patient_id = st.text_input(
                "🏥 ID Patient (optionnel)",
                placeholder="Ex: P001, P002...",
                key="patient_id_chat"
            )
        with col2:
            if st.button("💾 Sauvegarder contexte", use_container_width=True):
                if patient_id and st.session_state.agent_messages:
                    loop = asyncio.new_event_loop()
                    loop.run_until_complete(
                        st.session_state.ai_agent.add_medical_context(
                            patient_id=patient_id,
                            context_type="conversation",
                            data={
                                "messages": st.session_state.agent_messages[-5:],
                                "timestamp": datetime.now().isoformat()
                            }
                        )
                    )
                    loop.close()
                    st.success(f"✅ Contexte sauvegardé pour {patient_id}")
                elif not patient_id:
                    st.warning("⚠️ Entrez un ID patient")
        
        st.markdown("---")
        
        # Display chat messages
        for message in st.session_state.agent_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show tool calls
                if message.get("tool_calls"):
                    with st.expander(f"🔧 {len(message['tool_calls'])} outil(s) utilisé(s)"):
                        for i, tool_call in enumerate(message["tool_calls"]):
                            st.markdown(f"**Outil {i+1}:** `{tool_call['tool']}`")
                            st.json(tool_call)
                
                # Show context info
                if show_context and message.get("context_used", 0) > 0:
                    st.caption(f"📚 {message['context_used']} contexte(s) utilisé(s)")
        
        # Chat input
        if prompt := st.chat_input("💬 Message pour l'agent..."):
            # Add user message
            st.session_state.agent_messages.append({
                "role": "user",
                "content": prompt,
                "timestamp": datetime.now().isoformat()
            })
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Process with agent
            with st.chat_message("assistant"):
                with st.spinner("🤖 Agent en réflexion..."):
                    response, tool_calls, context_count = process_with_agent(
                        prompt,
                        patient_id=patient_id if patient_id else None,
                        enable_tools=enable_tools
                    )
                    
                    st.markdown(response)
                    
                    # Show tools used
                    if tool_calls:
                        with st.expander(f"🔧 {len(tool_calls)} outil(s) utilisé(s)"):
                            for i, tc in enumerate(tool_calls):
                                st.markdown(f"**Outil {i+1}:** `{tc['tool']}`")
                                st.json(tc)
                    
                    # Show context
                    if show_context and context_count > 0:
                        st.caption(f"📚 {context_count} contexte(s) utilisé(s)")
            
            # Add assistant response
            st.session_state.agent_messages.append({
                "role": "assistant",
                "content": response,
                "tool_calls": tool_calls,
                "context_used": context_count,
                "timestamp": datetime.now().isoformat()
            })
    
    # ========== TAB 2: MEMORY ==========
    with tab2:
        st.subheader("🧠 Mémoire ChromaDB")
        
        # Statistics
        col1, col2, col3 = st.columns(3)
        
        agent = st.session_state.ai_agent
        
        with col1:
            conv_count = len(agent.conversation_collection.get()["documents"])
            st.metric("💬 Conversations", conv_count)
        
        with col2:
            medical_count = len(agent.medical_context_collection.get()["documents"])
            st.metric("🏥 Contextes médicaux", medical_count)
        
        with col3:
            tool_count = len(agent.tool_usage_collection.get()["documents"])
            st.metric("🔧 Outils utilisés", tool_count)
        
        st.markdown("---")
        
        # Search in memory
        st.markdown("### 🔍 Rechercher dans la mémoire")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            search_query = st.text_input(
                "Requête de recherche",
                placeholder="Ex: pneumonie, patient P001, diagnostic..."
            )
        
        with col2:
            search_type = st.selectbox(
                "Type",
                ["Conversations", "Médical", "Outils"]
            )
        
        if st.button("🔍 Rechercher", type="primary", use_container_width=True):
            if search_query:
                collection_map = {
                    "Conversations": agent.conversation_collection,
                    "Médical": agent.medical_context_collection,
                    "Outils": agent.tool_usage_collection
                }
                
                collection = collection_map[search_type]
                
                try:
                    results = collection.query(
                        query_texts=[search_query],
                        n_results=10
                    )
                    
                    if results["documents"] and results["documents"][0]:
                        st.success(f"✅ {len(results['documents'][0])} résultat(s) trouvé(s)")
                        
                        for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
                            with st.expander(f"📄 Résultat {i+1} - {meta.get('timestamp', 'N/A')[:19]}"):
                                st.markdown("**Contenu:**")
                                st.text_area("", doc, height=100, key=f"doc_{i}", disabled=True)
                                st.markdown("**Métadonnées:**")
                                st.json(meta)
                    else:
                        st.warning("❌ Aucun résultat trouvé")
                
                except Exception as e:
                    st.error(f"❌ Erreur de recherche: {str(e)}")
            else:
                st.warning("⚠️ Entrez une requête de recherche")
    
    # ========== TAB 3: TOOLS ==========
    with tab3:
        st.subheader("🔧 Outils MCP Disponibles")
        
        tools = st.session_state.ai_agent.available_tools
        
        st.info(f"**{len(tools)} outil(s) MCP disponible(s)**")
        
        # Group by category
        categories = {}
        for tool in tools:
            cat = tool.get("category", "other")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(tool)
        
        # Display by category
        for category, cat_tools in sorted(categories.items()):
            st.markdown(f"### 📁 {category.upper()}")
            
            for tool in cat_tools:
                with st.expander(f"🔧 **{tool['name']}** - {tool['description']}"):
                    st.markdown(f"**Catégorie:** {tool['category']}")
                    st.markdown(f"**Paramètres:** `{', '.join(tool['parameters'])}`")
                    
                    st.markdown("---")
                    st.markdown("**🧪 Tester l'outil:**")
                    
                    # Input fields for parameters
                    test_params = {}
                    for param in tool["parameters"]:
                        test_params[param] = st.text_input(
                            f"📝 {param}",
                            key=f"test_{tool['name']}_{param}",
                            placeholder=f"Valeur pour {param}"
                        )
                    
                    # Execute button
                    if st.button(f"▶️ Exécuter {tool['name']}", key=f"exec_{tool['name']}", type="primary"):
                        with st.spinner(f"Exécution de {tool['name']}..."):
                            loop = asyncio.new_event_loop()
                            result = loop.run_until_complete(
                                st.session_state.ai_agent.call_mcp_tool(
                                    tool['name'],
                                    test_params
                                )
                            )
                            loop.close()
                            
                            if result.get("success"):
                                st.success("✅ Exécution réussie")
                                st.json(result)
                            else:
                                st.error(f"❌ Erreur: {result.get('error', 'Unknown error')}")
                                st.json(result)
                    
                    st.markdown("---")

if __name__ == "__main__":
    show()