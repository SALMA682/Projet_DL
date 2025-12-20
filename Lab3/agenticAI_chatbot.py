# mcp_server.py
import asyncio
import json
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import PyPDF2
from pathlib import Path

@dataclass
class Tool:
    name: str
    description: str
    input_schema: Dict[str, Any]

@dataclass
class Resource:
    uri: str
    name: str
    mimeType: str
    description: str

class MCPServer:
    """MCP Server implementing the Model Context Protocol"""
    
    def __init__(self):
        self.pdf_content = ""
        self.chunks = []
        self.tools = self._initialize_tools()
        self.resources = []
    
    def _initialize_tools(self) -> List[Tool]:
        return [
            # Document Processing Tools
            Tool(
                name="load_pdf",
                description="Load and process a PDF document for RAG",
                input_schema={
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Path to the PDF file"}
                    },
                    "required": ["file_path"]
                }
            ),
            Tool(
                name="load_text_file",
                description="Load and process text files (txt, md, json)",
                input_schema={
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"}
                    },
                    "required": ["file_path"]
                }
            ),
            
            # Search & Retrieval Tools
            Tool(
                name="search_context",
                description="Search for relevant context from loaded documents",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "top_k": {"type": "integer", "description": "Number of results", "default": 3}
                    },
                    "required": ["query"]
                }
            ),
            
            # LLM Tools
            Tool(
                name="query_ollama",
                description="Query Ollama with optional context",
                input_schema={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "model": {"type": "string", "default": "gemma:2b"},
                        "temperature": {"type": "number", "default": 0.7},
                        "top_k": {"type": "integer", "default": 40},
                        "top_p": {"type": "number", "default": 0.9},
                        "context": {"type": "string", "default": ""}
                    },
                    "required": ["prompt"]
                }
            ),
            Tool(
                name="summarize_text",
                description="Summarize long text using LLM",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "max_words": {"type": "integer", "default": 200}
                    },
                    "required": ["text"]
                }
            ),
            
            # File Operations Tools
            Tool(
                name="save_to_file",
                description="Save generated content to a file",
                input_schema={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "file_path": {"type": "string"},
                        "format": {"type": "string", "enum": ["txt", "md", "json"]}
                    },
                    "required": ["content", "file_path"]
                }
            ),
            Tool(
                name="list_files",
                description="List files in a directory",
                input_schema={
                    "type": "object",
                    "properties": {
                        "directory": {"type": "string"},
                        "pattern": {"type": "string", "default": "*"}
                    },
                    "required": ["directory"]
                }
            ),
            
            # Memory & Context Tools
            Tool(
                name="save_conversation",
                description="Save conversation history to JSON file",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string"},
                        "title": {"type": "string"}
                    },
                    "required": ["session_id"]
                }
            ),
            Tool(
                name="recall_conversation",
                description="Load previous conversation from JSON file",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string"}
                    },
                    "required": ["session_id"]
                }
            ),
            
            # Utility Tools
            Tool(
                name="calculate",
                description="Perform mathematical calculations",
                input_schema={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string"}
                    },
                    "required": ["expression"]
                }
            ),
            Tool(
                name="get_current_time",
                description="Get current date and time",
                input_schema={
                    "type": "object",
                    "properties": {
                        "timezone": {"type": "string", "default": "UTC"},
                        "format": {"type": "string", "default": "%Y-%m-%d %H:%M:%S"}
                    }
                }
            ),
            Tool(
                name="count_tokens",
                description="Count approximate tokens in text",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"}
                    },
                    "required": ["text"]
                }
            ),
            Tool(
                name="extract_keywords",
                description="Extract important keywords from text",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "max_keywords": {"type": "integer", "default": 10}
                    },
                    "required": ["text"]
                }
            )
        ]
    
    async def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools"""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema
            }
            for tool in self.tools
        ]
    
    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool"""
        if name == "load_pdf":
            return await self._load_pdf(arguments["file_path"])
        elif name == "load_text_file":
            return await self._load_text_file(arguments["file_path"])
        elif name == "search_context":
            return await self._search_context(
                arguments["query"],
                arguments.get("top_k", 3)
            )
        elif name == "query_ollama":
            return await self._query_ollama(arguments)
        elif name == "summarize_text":
            return await self._summarize_text(arguments["text"], arguments.get("max_words", 200))
        elif name == "save_to_file":
            return await self._save_to_file(
                arguments["content"],
                arguments["file_path"],
                arguments.get("format", "txt")
            )
        elif name == "list_files":
            return await self._list_files(
                arguments["directory"],
                arguments.get("pattern", "*")
            )
        elif name == "save_conversation":
            return await self._save_conversation(
                arguments["session_id"],
                arguments.get("title", "Untitled")
            )
        elif name == "recall_conversation":
            return await self._recall_conversation(arguments["session_id"])
        elif name == "calculate":
            return await self._calculate(arguments["expression"])
        elif name == "get_current_time":
            return await self._get_current_time(
                arguments.get("timezone", "UTC"),
                arguments.get("format", "%Y-%m-%d %H:%M:%S")
            )
        elif name == "count_tokens":
            return await self._count_tokens(arguments["text"])
        elif name == "extract_keywords":
            return await self._extract_keywords(
                arguments["text"],
                arguments.get("max_keywords", 10)
            )
        else:
            return {"error": f"Unknown tool: {name}"}
    
    async def _load_pdf(self, file_path: str) -> Dict[str, Any]:
        """Load and process PDF"""
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            self.pdf_content = text
            self.chunks = self._chunk_text(text)
            
            # Register as resource
            self.resources.append(Resource(
                uri=f"pdf://{file_path}",
                name=Path(file_path).name,
                mimeType="application/pdf",
                description=f"PDF document with {len(self.chunks)} chunks"
            ))
            
            return {
                "success": True,
                "chunks": len(self.chunks),
                "text_length": len(text)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _load_text_file(self, file_path: str) -> Dict[str, Any]:
        """Load text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            self.pdf_content += "\n" + text
            new_chunks = self._chunk_text(text)
            self.chunks.extend(new_chunks)
            
            self.resources.append(Resource(
                uri=f"file://{file_path}",
                name=Path(file_path).name,
                mimeType="text/plain",
                description=f"Text file with {len(new_chunks)} chunks"
            ))
            
            return {
                "success": True,
                "chunks": len(new_chunks),
                "text_length": len(text)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _summarize_text(self, text: str, max_words: int) -> Dict[str, Any]:
        """Summarize text using Ollama"""
        prompt = f"Summarize the following text in approximately {max_words} words:\n\n{text}"
        return await self._query_ollama({
            "prompt": prompt,
            "model": "gemma:2b",
            "temperature": 0.5
        })
    
    async def _save_to_file(self, content: str, file_path: str, format: str) -> Dict[str, Any]:
        """Save content to file"""
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                if format == "json":
                    import json
                    json.dump({"content": content}, f, indent=2)
                else:
                    f.write(content)
            
            return {"success": True, "file_path": file_path}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _list_files(self, directory: str, pattern: str) -> Dict[str, Any]:
        """List files in directory"""
        try:
            import glob
            files = glob.glob(f"{directory}/{pattern}")
            return {
                "success": True,
                "files": [Path(f).name for f in files],
                "count": len(files)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _save_conversation(self, session_id: str, title: str) -> Dict[str, Any]:
        """Save conversation to JSON"""
        try:
            import json
            from datetime import datetime
            
            save_path = f"conversations/{session_id}.json"
            Path("conversations").mkdir(exist_ok=True)
            
            data = {
                "session_id": session_id,
                "title": title,
                "timestamp": datetime.now().isoformat(),
                "chunks_loaded": len(self.chunks)
            }
            
            with open(save_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            return {"success": True, "saved_to": save_path}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _recall_conversation(self, session_id: str) -> Dict[str, Any]:
        """Load conversation from JSON"""
        try:
            import json
            
            load_path = f"conversations/{session_id}.json"
            with open(load_path, 'r') as f:
                data = json.load(f)
            
            return {"success": True, "conversation": data}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _calculate(self, expression: str) -> Dict[str, Any]:
        """Perform calculation"""
        try:
            # Safe eval for math expressions only
            allowed_names = {
                'abs': abs, 'round': round, 'min': min, 'max': max,
                'sum': sum, 'pow': pow
            }
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return {"success": True, "result": result, "expression": expression}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _get_current_time(self, timezone: str, format: str) -> Dict[str, Any]:
        """Get current time"""
        try:
            from datetime import datetime
            import pytz
            
            if timezone == "UTC":
                tz = pytz.UTC
            else:
                tz = pytz.timezone(timezone)
            
            now = datetime.now(tz)
            formatted = now.strftime(format)
            
            return {
                "success": True,
                "time": formatted,
                "timezone": timezone,
                "iso": now.isoformat()
            }
        except Exception as e:
            # Fallback without timezone support
            from datetime import datetime
            now = datetime.now()
            return {
                "success": True,
                "time": now.strftime(format),
                "timezone": "local"
            }
    
    async def _count_tokens(self, text: str) -> Dict[str, Any]:
        """Count approximate tokens"""
        # Simple approximation: ~4 chars per token
        words = text.split()
        chars = len(text)
        
        approximate_tokens = chars // 4
        
        return {
            "success": True,
            "approximate_tokens": approximate_tokens,
            "words": len(words),
            "characters": chars
        }
    
    async def _extract_keywords(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extract keywords using simple frequency analysis"""
        try:
            import re
            from collections import Counter
            
            # Remove common stop words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                         'of', 'with', 'is', 'was', 'are', 'were', 'be', 'been', 'being',
                         'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                         'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'}
            
            # Extract words
            words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
            
            # Filter and count
            filtered = [w for w in words if w not in stop_words and len(w) > 3]
            counter = Counter(filtered)
            
            keywords = [word for word, count in counter.most_common(max_keywords)]
            
            return {
                "success": True,
                "keywords": keywords,
                "count": len(keywords)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Split text into chunks"""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks
    
    async def _search_context(self, query: str, top_k: int) -> Dict[str, Any]:
        """Search for relevant context"""
        if not self.chunks:
            return {"chunks": [], "message": "No documents loaded"}
        
        query_words = set(query.lower().split())
        scored_chunks = []
        
        for chunk in self.chunks:
            chunk_words = set(chunk.lower().split())
            score = len(query_words.intersection(chunk_words))
            scored_chunks.append((score, chunk))
        
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        relevant = [chunk for _, chunk in scored_chunks[:top_k]]
        
        return {"chunks": relevant, "count": len(relevant)}
    
    async def _query_ollama(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Query Ollama API"""
        import requests
        
        prompt = args["prompt"]
        context = args.get("context", "")
        
        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
        
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": args.get("model", "gemma:2b"),
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": args.get("temperature", 0.7),
                "top_k": args.get("top_k", 40),
                "top_p": args.get("top_p", 0.9)
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            return {
                "success": True,
                "response": response.json()["response"]
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def list_resources(self) -> List[Dict[str, Any]]:
        """List available resources"""
        return [
            {
                "uri": r.uri,
                "name": r.name,
                "mimeType": r.mimeType,
                "description": r.description
            }
            for r in self.resources
        ]


# mcp_client.py
class MCPClient:
    """MCP Client for interacting with the server"""
    
    def __init__(self, server: MCPServer):
        self.server = server
        self.conversation_history = []
    
    async def initialize(self):
        """Initialize connection to server"""
        self.tools = await self.server.list_tools()
        self.resources = await self.server.list_resources()
        return {
            "protocolVersion": "1.0",
            "capabilities": {
                "tools": True,
                "resources": True
            },
            "serverInfo": {
                "name": "EMSI-RAG-Agent",
                "version": "1.0.0"
            }
        }
    
    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool through the server"""
        result = await self.server.call_tool(tool_name, arguments)
        return result
    
    async def agent_loop(self, user_query: str, use_rag: bool = True) -> str:
        """Main agent loop with reasoning"""
        
        # Step 1: Determine if we need context
        context = ""
        if use_rag and self.server.chunks:
            search_result = await self.execute_tool(
                "search_context",
                {"query": user_query, "top_k": 3}
            )
            if search_result.get("chunks"):
                context = "\n\n".join(search_result["chunks"])
        
        # Step 2: Query the model
        query_result = await self.execute_tool(
            "query_ollama",
            {
                "prompt": user_query,
                "context": context,
                "model": "gemma:2b",
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.9
            }
        )
        
        # Step 3: Handle response
        if query_result.get("success"):
            response = query_result["response"]
            self.conversation_history.append({
                "role": "user",
                "content": user_query
            })
            self.conversation_history.append({
                "role": "assistant",
                "content": response,
                "context_used": bool(context)
            })
            return response
        else:
            return f"Error: {query_result.get('error', 'Unknown error')}"
    
    async def load_document(self, file_path: str) -> Dict[str, Any]:
        """Load a document for RAG"""
        return await self.execute_tool("load_pdf", {"file_path": file_path})


# streamlit_app.py - Updated UI
import streamlit as st
import asyncio
import time

st.set_page_config(
    page_title="MCP AI Agent",
    page_icon="🤖",
    layout="wide"
)

# Initialize MCP components
@st.cache_resource
def get_mcp_components():
    server = MCPServer()
    client = MCPClient(server)
    return server, client

server, client = get_mcp_components()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "initialized" not in st.session_state:
    asyncio.run(client.initialize())
    st.session_state.initialized = True

st.title("🤖 MCP AI Agent with RAG")
st.markdown("*Model Context Protocol Agent with Ollama*")

# Sidebar
with st.sidebar:
    st.header("⚙️ Agent Configuration")
    
    # Model settings
    model = st.selectbox("Model", ["gemma:2b", "gemma:7b", "llama2", "mistral"])
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    top_k = st.slider("Top-K", 1, 100, 40, 1)
    top_p = st.slider("Top-P", 0.0, 1.0, 0.9, 0.05)
    
    st.divider()
    
    # MCP Tools
    st.header("🛠️ MCP Tools")
    if st.button("List Available Tools"):
        tools = asyncio.run(client.server.list_tools())
        for tool in tools:
            with st.expander(f"🔧 {tool['name']}"):
                st.write(tool['description'])
                st.json(tool['inputSchema'])
    
    st.divider()
    
    # Document Upload
    st.header("📄 RAG Documents")
    uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
    
    if uploaded_file:
        # Save temporarily
        temp_path = f"/tmp/{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("Load Document"):
            with st.spinner("Loading document..."):
                result = asyncio.run(client.load_document(temp_path))
                if result.get("success"):
                    st.success(f"✅ Loaded {result['chunks']} chunks")
                else:
                    st.error(f"❌ Error: {result.get('error')}")
    
    # Resources
    resources = asyncio.run(client.server.list_resources())
    if resources:
        st.info(f"📚 {len(resources)} document(s) loaded")
    
    st.divider()
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("context_used"):
            st.caption("🔍 Used RAG context")

# Chat input
if prompt := st.chat_input("Ask the agent..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Agent thinking..."):
            start_time = time.time()
            
            # Run agent loop
            response = asyncio.run(client.agent_loop(prompt, use_rag=True))
            
            elapsed = time.time() - start_time
            
            st.markdown(response)
            st.caption(f"⏱️ {elapsed:.2f}s")
            
            # Check if context was used
            context_used = len(server.chunks) > 0
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "context_used": context_used
    })

# Footer
st.divider()
st.markdown("""
### 🏗️ MCP Architecture:
- **MCP Server**: Manages tools, resources, and document processing
- **MCP Client**: Orchestrates agent loop and tool execution
- **Agent Loop**: Reasoning → Context Retrieval → Query → Response

### 🔧 Available Tools:
1. `load_pdf` - Load documents for RAG
2. `search_context` - Retrieve relevant chunks
3. `query_ollama` - Query LLM with context

### 📋 Setup:
```bash
pip install streamlit PyPDF2 requests
ollama pull gemma:2b
ollama serve
streamlit run streamlit_app.py
```
""")