import streamlit as st
import json
import requests
from datetime import datetime
from typing import Dict, List

def show():
    st.header("📡 MCP Client - Intégration avec LLM")
    st.markdown("Client pour appeler les outils MCP et les intégrer avec Ollama")
    
    # Initialize client state
    if "mcp_history" not in st.session_state:
        st.session_state.mcp_history = []
    
    if "available_tools" not in st.session_state:
        st.session_state.available_tools = load_available_tools()
    
    # Sidebar configuration
    with st.sidebar:
        st.subheader("⚙️ Configuration Client")
        
        mcp_server_url = st.text_input(
            "URL du serveur MCP",
            value="http://localhost:8080"
        )
        
        ollama_url = st.text_input(
            "URL Ollama",
            value="http://localhost:11434"
        )
        
        enable_tool_calls = st.checkbox("Activer appels d'outils", value=True)
        
        auto_execute = st.checkbox("Exécution automatique", value=False)
        
        st.divider()
        
        st.markdown("**Statistiques:**")
        st.metric("Outils disponibles", len(st.session_state.available_tools))
        st.metric("Appels effectués", len(st.session_state.mcp_history))
        
        if st.button("🔄 Rafraîchir outils", use_container_width=True):
            st.session_state.available_tools = load_available_tools()
            st.success("✅ Outils rechargés")
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat avec Outils", "🔧 Appel Direct", "📊 Historique", "🛠️ Outils"])
    
    # Tab 1: Chat with Tools
    with tab1:
        st.subheader("💬 Chat avec intégration d'outils")
        
        st.info("""
        L'assistant peut utiliser automatiquement les outils MCP pour répondre à vos questions.
        Exemple: "Calcule 25 * 48" → L'assistant utilisera l'outil calculator
        """)
        
        # Chat interface
        if "mcp_chat_messages" not in st.session_state:
            st.session_state.mcp_chat_messages = []
        
        # Display chat messages
        for message in st.session_state.mcp_chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show tool calls if any
                if "tool_calls" in message:
                    with st.expander("🔧 Outils utilisés"):
                        for tool_call in message["tool_calls"]:
                            st.json(tool_call)
        
        # Chat input
        if prompt := st.chat_input("Posez une question (l'assistant peut utiliser des outils)"):
            # Add user message
            st.session_state.mcp_chat_messages.append({
                "role": "user",
                "content": prompt
            })
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Process with LLM and tools
            with st.chat_message("assistant"):
                with st.spinner("Traitement avec outils MCP..."):
                    response, tool_calls = process_with_tools(
                        prompt,
                        st.session_state.mcp_chat_messages[:-1],
                        st.session_state.available_tools,
                        enable_tool_calls
                    )
                    
                    st.markdown(response)
                    
                    if tool_calls:
                        with st.expander("🔧 Outils utilisés"):
                            for tc in tool_calls:
                                st.json(tc)
            
            # Add assistant response
            st.session_state.mcp_chat_messages.append({
                "role": "assistant",
                "content": response,
                "tool_calls": tool_calls if tool_calls else []
            })
        
        # Clear chat
        if st.session_state.mcp_chat_messages:
            if st.button("🗑️ Effacer la conversation"):
                st.session_state.mcp_chat_messages = []
                st.rerun()
    
    # Tab 2: Direct Tool Call
    with tab2:
        st.subheader("🔧 Appel direct d'outil")
        
        if not st.session_state.available_tools:
            st.warning("Aucun outil disponible")
        else:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                selected_tool = st.selectbox(
                    "Sélectionner un outil",
                    options=[t["name"] for t in st.session_state.available_tools],
                    format_func=lambda x: f"{x} - {get_tool_description(x)}"
                )
            
            tool = next((t for t in st.session_state.available_tools if t["name"] == selected_tool), None)
            
            if tool:
                st.markdown(f"**Description:** {tool['description']}")
                st.markdown(f"**Catégorie:** {tool['category']}")
                st.markdown(f"**Paramètres:** {', '.join(tool['parameters'])}")
                
                # Parameter inputs
                st.markdown("**Entrer les paramètres:**")
                params = {}
                
                for param in tool["parameters"]:
                    params[param] = st.text_input(
                        f"{param}",
                        key=f"direct_{param}",
                        placeholder=f"Valeur pour {param}"
                    )
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if st.button("▶️ Exécuter", type="primary", use_container_width=True):
                        result = call_tool_directly(selected_tool, params)
                        st.session_state.direct_call_result = result
                        
                        # Add to history
                        st.session_state.mcp_history.append({
                            "tool": selected_tool,
                            "params": params,
                            "result": result,
                            "timestamp": datetime.now().isoformat(),
                            "type": "direct"
                        })
                
                with col2:
                    if st.button("📋 JSON", use_container_width=True):
                        st.code(json.dumps({
                            "tool": selected_tool,
                            "parameters": params
                        }, indent=2), language="json")
                
                with col3:
                    if st.button("🔄 Réinitialiser", use_container_width=True):
                        st.rerun()
                
                # Display result
                if "direct_call_result" in st.session_state:
                    st.markdown("---")
                    st.markdown("**📤 Résultat:**")
                    
                    result = st.session_state.direct_call_result
                    
                    if result.get("success"):
                        st.success("✅ Exécution réussie")
                        st.json(result)
                    else:
                        st.error(f"❌ Erreur: {result.get('error', 'Unknown')}")
                        st.json(result)
    
    # Tab 3: History
    with tab3:
        st.subheader("📊 Historique des appels")
        
        if not st.session_state.mcp_history:
            st.info("Aucun appel d'outil dans l'historique")
        else:
            # Filters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                type_filter = st.selectbox("Type", ["Tous", "direct", "chat"])
            with col2:
                tool_filter = st.multiselect(
                    "Outils",
                    options=list(set([h["tool"] for h in st.session_state.mcp_history]))
                )
            with col3:
                limit = st.number_input("Afficher les derniers", 1, 100, 20)
            
            # Filter history
            filtered_history = st.session_state.mcp_history.copy()
            
            if type_filter != "Tous":
                filtered_history = [h for h in filtered_history if h.get("type") == type_filter]
            
            if tool_filter:
                filtered_history = [h for h in filtered_history if h["tool"] in tool_filter]
            
            # Display history
            st.markdown(f"**{len(filtered_history)} appel(s) trouvé(s)**")
            
            for i, call in enumerate(reversed(filtered_history[-limit:])):
                with st.expander(
                    f"🔧 {call['tool']} - {call['timestamp'][:19]}",
                    expanded=False
                ):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Paramètres:**")
                        st.json(call["params"])
                    
                    with col2:
                        st.markdown("**Résultat:**")
                        st.json(call["result"])
                    
                    st.markdown(f"**Type:** {call.get('type', 'unknown')}")
                    st.markdown(f"**Timestamp:** {call['timestamp']}")
            
            # Clear history
            if st.button("🗑️ Effacer l'historique", use_container_width=True):
                st.session_state.mcp_history = []
                st.rerun()
    
    # Tab 4: Available Tools
    with tab4:
        st.subheader("🛠️ Outils disponibles")
        
        if st.button("🔄 Rafraîchir la liste"):
            st.session_state.available_tools = load_available_tools()
            st.rerun()
        
        st.markdown(f"**{len(st.session_state.available_tools)} outil(s) disponible(s)**")
        
        # Group by category
        categories = {}
        for tool in st.session_state.available_tools:
            cat = tool.get("category", "other")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(tool)
        
        # Display by category
        for category, tools in categories.items():
            st.markdown(f"### 📁 {category.upper()} ({len(tools)})")
            
            for tool in tools:
                with st.expander(f"🔧 {tool['name']}"):
                    st.markdown(f"**Description:** {tool['description']}")
                    st.markdown(f"**Paramètres:** {', '.join(tool['parameters'])}")
                    st.markdown(f"**Type de retour:** {tool.get('return_type', 'any')}")
                    
                    if "examples" in tool:
                        st.markdown("**Exemples:**")
                        for ex in tool["examples"]:
                            st.code(json.dumps(ex, indent=2), language="json")

def load_available_tools() -> List[Dict]:
    """Load available tools from MCP server"""
    # Simulate loading tools (in real implementation, call MCP server API)
    return [
        {
            "name": "web_search",
            "description": "Search the web for information",
            "parameters": ["query", "limit"],
            "category": "search",
            "return_type": "list",
            "examples": [{"query": "AI news", "limit": 10}]
        },
        {
            "name": "calculator",
            "description": "Perform mathematical calculations",
            "parameters": ["expression"],
            "category": "computation",
            "return_type": "number",
            "examples": [{"expression": "2 + 2"}]
        },
        {
            "name": "file_read",
            "description": "Read file content",
            "parameters": ["path"],
            "category": "filesystem",
            "return_type": "string"
        },
        {
            "name": "weather_get",
            "description": "Get weather information",
            "parameters": ["location"],
            "category": "data",
            "return_type": "dict"
        }
    ]

def get_tool_description(tool_name: str) -> str:
    """Get tool description"""
    tool = next((t for t in st.session_state.available_tools if t["name"] == tool_name), None)
    return tool["description"] if tool else ""

def call_tool_directly(tool_name: str, params: Dict) -> Dict:
    """Call a tool directly"""
    try:
        # Simulate tool execution
        if tool_name == "calculator":
            result = eval(params.get("expression", "0"))
            return {
                "success": True,
                "tool": tool_name,
                "result": result,
                "timestamp": datetime.now().isoformat()
            }
        
        elif tool_name == "web_search":
            return {
                "success": True,
                "tool": tool_name,
                "result": [
                    {"title": "Result 1", "url": "https://example.com/1"},
                    {"title": "Result 2", "url": "https://example.com/2"}
                ],
                "timestamp": datetime.now().isoformat()
            }
        
        else:
            return {
                "success": True,
                "tool": tool_name,
                "result": f"Executed {tool_name} with {params}",
                "timestamp": datetime.now().isoformat()
            }
    
    except Exception as e:
        return {
            "success": False,
            "tool": tool_name,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

def process_with_tools(prompt: str, history: List[Dict], tools: List[Dict], enable_tools: bool) -> tuple:
    """Process prompt with LLM and tools"""
    tool_calls = []
    
    # Simple tool detection (in real implementation, use LLM function calling)
    if enable_tools:
        # Check if prompt needs calculator
        if any(op in prompt for op in ['+', '-', '*', '/', 'calcul', 'calculate']):
            # Extract expression (simplified)
            import re
            numbers = re.findall(r'\d+', prompt)
            if len(numbers) >= 2:
                expr = f"{numbers[0]} + {numbers[1]}"  # Simplified
                result = call_tool_directly("calculator", {"expression": expr})
                tool_calls.append(result)
                
                response = f"J'ai calculé: {expr} = {result.get('result', 'error')}"
                return response, tool_calls
    
    # Call Ollama normally
    try:
        url = "http://localhost:11434/api/chat"
        
        messages = []
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": "gemma2:2b",
            "messages": messages,
            "stream": False
        }
        
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        return result["message"]["content"], tool_calls
    
    except Exception as e:
        return f"❌ Erreur: {str(e)}", tool_calls