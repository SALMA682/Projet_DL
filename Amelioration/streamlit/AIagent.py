"""
AI Agent with MCP Server/Client Architecture and ChromaDB
Integrates with: Streamlit UI, Ollama (gemma2:2b), FastMCP Server, ChromaDB
"""

import asyncio
import json
import requests
from typing import Dict, List, Optional, Any
from datetime import datetime
import chromadb
from chromadb.config import Settings

class MedicalAIAgent:
    """
    AI Agent that uses MCP for communication, Ollama for LLM, and ChromaDB for memory
    """
    
    def __init__(
        self, 
        agent_id: str = "medical_ai_agent",
        ollama_url: str = "http://localhost:11434",
        mcp_server_url: str = "http://localhost:8080",
        model_name: str = "gemma2:2b"
    ):
        self.agent_id = agent_id
        self.ollama_url = ollama_url
        self.mcp_server_url = mcp_server_url
        self.model_name = model_name
        self.conversation_history = []
        
        # Initialize ChromaDB (same as your mcp_server.py)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_data")
        
        # Create collections for different memory types
        self.conversation_collection = self._get_or_create_collection("agent_conversations")
        self.medical_context_collection = self._get_or_create_collection("medical_context")
        self.tool_usage_collection = self._get_or_create_collection("tool_usage_history")
        
        # Load available MCP tools
        self.available_tools = self._load_mcp_tools()
        
        print(f"✓ AI Agent '{agent_id}' initialized")
        print(f"  - Ollama Model: {model_name}")
        print(f"  - ChromaDB Collections: 3")
        print(f"  - Available MCP Tools: {len(self.available_tools)}")
    
    def _get_or_create_collection(self, name: str):
        """Get or create a ChromaDB collection"""
        try:
            return self.chroma_client.get_collection(name)
        except:
            return self.chroma_client.create_collection(
                name=name,
                metadata={"description": f"Collection for {name}"}
            )
    
    def _load_mcp_tools(self) -> List[Dict]:
        """Load available MCP tools from your mcp_server.py"""
        return [
            {
                "name": "add_document",
                "description": "Add a document to ChromaDB knowledge base",
                "parameters": ["text"],
                "category": "knowledge",
                "mcp_endpoint": "/tools/add_document"
            },
            {
                "name": "rag_query",
                "description": "Query the knowledge base using RAG",
                "parameters": ["query"],
                "category": "search",
                "mcp_endpoint": "/tools/rag_query"
            },
            {
                "name": "chatbot",
                "description": "Simple chatbot interaction",
                "parameters": ["prompt"],
                "category": "chat",
                "mcp_endpoint": "/tools/chatbot"
            },
            {
                "name": "analyze_pneumonia",
                "description": "Analyze chest X-ray for pneumonia detection",
                "parameters": ["image_path", "patient_id"],
                "category": "medical",
                "mcp_endpoint": "/tools/analyze_pneumonia"
            }
        ]
    
    async def call_ollama(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        context: Optional[List[str]] = None
    ) -> str:
        """Call Ollama LLM (gemma2:2b)"""
        try:
            # Build messages
            messages = []
            
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            # Add context if available
            if context:
                context_text = "\n".join([f"- {ctx}" for ctx in context])
                messages.append({
                    "role": "system",
                    "content": f"Relevant context:\n{context_text}"
                })
            
            # Add conversation history (last 5 messages)
            for msg in self.conversation_history[-5:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
            
            # Add current prompt
            messages.append({"role": "user", "content": prompt})
            
            # Call Ollama API
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False
                },
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            return result["message"]["content"]
        
        except Exception as e:
            return f"❌ Ollama Error: {str(e)}"
    
    async def call_mcp_tool(self, tool_name: str, params: Dict) -> Dict:
        """Call MCP tool from your mcp_server.py"""
        try:
            # Find tool
            tool = next((t for t in self.available_tools if t["name"] == tool_name), None)
            if not tool:
                return {"success": False, "error": f"Tool {tool_name} not found"}
            
            # For now, simulate MCP tool calls (you'll replace this with actual HTTP calls)
            # In production, this would call your FastMCP server endpoints
            
            if tool_name == "add_document":
                result = {
                    "success": True,
                    "status": "added",
                    "text": params.get("text", "")
                }
            
            elif tool_name == "rag_query":
                # Query ChromaDB directly (same as your mcp_server does)
                query = params.get("query", "")
                # Use your documents collection
                docs_collection = self.chroma_client.get_or_create_collection("documents")
                results = docs_collection.query(query_texts=[query], n_results=3)
                docs = results.get("documents", [[]])[0] if results.get("documents") else []
                
                result = {
                    "success": True,
                    "answer": f"Found {len(docs)} relevant documents",
                    "context": "\n".join(docs)
                }
            
            elif tool_name == "analyze_pneumonia":
                # This would call your pneumonia classification model
                result = {
                    "success": True,
                    "diagnosis": "Normal/Pneumonia",
                    "confidence": 0.92,
                    "patient_id": params.get("patient_id", "unknown")
                }
            
            else:
                result = {
                    "success": True,
                    "message": f"Tool {tool_name} executed",
                    "params": params
                }
            
            # Store tool usage in ChromaDB
            self.tool_usage_collection.add(
                documents=[json.dumps(result)],
                metadatas=[{
                    "tool": tool_name,
                    "timestamp": datetime.now().isoformat(),
                    "category": tool.get("category", "unknown")
                }],
                ids=[f"tool_{datetime.now().timestamp()}"]
            )
            
            return result
        
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _detect_tool_intent(self, prompt: str) -> Optional[Dict]:
        """Detect if user prompt requires a tool"""
        prompt_lower = prompt.lower()
        
        # RAG query detection
        if any(kw in prompt_lower for kw in ["cherche", "trouve", "recherche", "quel", "quoi", "comment"]):
            return {"tool": "rag_query", "params": {"query": prompt}}
        
        # Document addition detection
        if any(kw in prompt_lower for kw in ["ajoute", "sauvegarde", "stocke", "enregistre"]):
            return {"tool": "add_document", "params": {"text": prompt}}
        
        # Medical analysis detection
        if any(kw in prompt_lower for kw in ["analyse", "radiographie", "pneumonie", "poumon", "xray"]):
            return {"tool": "analyze_pneumonia", "params": {"image_path": "pending", "patient_id": "unknown"}}
        
        return None
    
    async def process_message(
        self, 
        user_message: str, 
        patient_id: Optional[str] = None,
        enable_tools: bool = True
    ) -> Dict[str, Any]:
        """
        Main message processing with tool calling and context awareness
        """
        timestamp = datetime.now().isoformat()
        
        # Store user message in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_message,
            "timestamp": timestamp
        })
        
        # Store in ChromaDB
        self.conversation_collection.add(
            documents=[user_message],
            metadatas=[{
                "role": "user",
                "timestamp": timestamp,
                "patient_id": patient_id or "general"
            }],
            ids=[f"msg_{datetime.now().timestamp()}"]
        )
        
        # Get relevant context from ChromaDB
        context = await self._retrieve_context(user_message, patient_id)
        
        # Detect tool intent
        tool_calls = []
        tool_results = []
        
        if enable_tools:
            tool_intent = self._detect_tool_intent(user_message)
            
            if tool_intent:
                tool_result = await self.call_mcp_tool(
                    tool_intent["tool"],
                    tool_intent["params"]
                )
                tool_calls.append({
                    "tool": tool_intent["tool"],
                    "params": tool_intent["params"],
                    "result": tool_result
                })
                tool_results.append(tool_result)
        
        # Build system prompt
        system_prompt = """Tu es un assistant médical intelligent qui utilise:
- ChromaDB pour stocker et récupérer des informations
- Des outils MCP pour analyser des images et chercher dans la base de connaissances
- Le contexte des conversations précédentes

Réponds de manière concise et professionnelle en français."""
        
        # Add tool results to context
        if tool_results:
            tool_context = [f"Résultat de l'outil: {json.dumps(tr)}" for tr in tool_results]
            context.extend(tool_context)
        
        # Call Ollama with context
        response = await self.call_ollama(user_message, system_prompt, context)
        
        # Store assistant response
        self.conversation_history.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().isoformat()
        })
        
        self.conversation_collection.add(
            documents=[response],
            metadatas=[{
                "role": "assistant",
                "timestamp": datetime.now().isoformat(),
                "patient_id": patient_id or "general"
            }],
            ids=[f"msg_{datetime.now().timestamp()}"]
        )
        
        return {
            "response": response,
            "tool_calls": tool_calls,
            "context_used": len(context),
            "timestamp": timestamp
        }
    
    async def _retrieve_context(self, query: str, patient_id: Optional[str]) -> List[str]:
        """Retrieve relevant context from ChromaDB"""
        contexts = []
        
        # Get recent conversation history
        try:
            conv_results = self.conversation_collection.query(
                query_texts=[query],
                n_results=3
            )
            if conv_results["documents"]:
                contexts.extend(conv_results["documents"][0])
        except:
            pass
        
        # Get patient-specific context if available
        if patient_id:
            try:
                patient_results = self.medical_context_collection.query(
                    query_texts=[query],
                    where={"patient_id": patient_id},
                    n_results=2
                )
                if patient_results["documents"]:
                    contexts.extend(patient_results["documents"][0])
            except:
                pass
        
        return contexts[:5]  # Limit to 5 most relevant contexts
    
    async def add_medical_context(
        self, 
        patient_id: str, 
        context_type: str, 
        data: Dict
    ):
        """Add medical context to ChromaDB"""
        self.medical_context_collection.add(
            documents=[json.dumps(data)],
            metadatas=[{
                "patient_id": patient_id,
                "context_type": context_type,
                "timestamp": datetime.now().isoformat()
            }],
            ids=[f"ctx_{patient_id}_{datetime.now().timestamp()}"]
        )
    
    def get_statistics(self) -> Dict:
        """Get agent statistics"""
        return {
            "total_conversations": len(self.conversation_collection.get()["documents"]),
            "total_tool_calls": len(self.tool_usage_collection.get()["documents"]),
            "medical_contexts": len(self.medical_context_collection.get()["documents"]),
            "available_tools": len(self.available_tools),
            "model": self.model_name
        }
    
    def clear_conversation_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("✓ Conversation history cleared")
    
    def export_conversation(self) -> List[Dict]:
        """Export conversation history"""
        return self.conversation_history.copy()


# Integration function for Streamlit
def integrate_with_streamlit(agent: MedicalAIAgent, enable_tools: bool = True):
    """
    Integration function for your Streamlit app (mcp_client.py UI)
    Replace the process_with_tools function with this
    """
    async def process_with_agent(
        prompt: str, 
        history: List[Dict], 
        patient_id: Optional[str] = None
    ) -> tuple:
        """Process message using the AI Agent"""
        
        # Set agent's conversation history from Streamlit
        agent.conversation_history = history
        
        # Process message
        result = await agent.process_message(
            prompt, 
            patient_id=patient_id,
            enable_tools=enable_tools
        )
        
        return result["response"], result["tool_calls"]
    
    return process_with_agent


# Example usage and testing
async def main():
    """Example usage"""
    
    # Initialize agent
    agent = MedicalAIAgent(
        agent_id="medical_assistant",
        ollama_url="http://localhost:11434",
        model_name="gemma2:2b"
    )
    
    print("\n" + "="*60)
    print("🤖 Medical AI Agent Ready")
    print("="*60)
    
    # Example 1: Simple conversation
    print("\n📝 Example 1: Simple conversation")
    result = await agent.process_message("Bonjour, comment ça va?")
    print(f"User: Bonjour, comment ça va?")
    print(f"Agent: {result['response']}")
    
    # Example 2: Tool usage (RAG query)
    print("\n📝 Example 2: RAG Query with tools")
    result = await agent.process_message("Recherche des informations sur la pneumonie")
    print(f"User: Recherche des informations sur la pneumonie")
    print(f"Agent: {result['response']}")
    print(f"Tools used: {len(result['tool_calls'])}")
    
    # Example 3: Medical context
    print("\n📝 Example 3: Adding medical context")
    await agent.add_medical_context(
        patient_id="P001",
        context_type="diagnosis",
        data={"condition": "pneumonia", "severity": "moderate"}
    )
    
    result = await agent.process_message(
        "Quel est l'état du patient P001?",
        patient_id="P001"
    )
    print(f"User: Quel est l'état du patient P001?")
    print(f"Agent: {result['response']}")
    
    # Statistics
    print("\n📊 Agent Statistics:")
    stats = agent.get_statistics()
    for key, value in stats.items():
        print(f"  - {key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())