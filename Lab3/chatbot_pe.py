import streamlit as st
import requests
import json

# Page configuration
st.set_page_config(
    page_title="EMSI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Title and description
st.title("🤖 EMSI Chatbot")
st.markdown("Powered by Ollama & Gemma 3:1b")

# Sidebar for parameters
with st.sidebar:
    st.header("⚙️ Model Parameters")
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness. Lower = more focused, Higher = more creative"
    )
    
    max_tokens = st.slider(
        "Max Tokens",
        min_value=50,
        max_value=4096,
        value=512,
        step=50,
        help="Maximum length of generated response"
    )
    
    top_k = st.slider(
        "Top-K",
        min_value=1,
        max_value=100,
        value=40,
        step=1,
        help="Limits vocabulary to K most likely tokens"
    )
    
    top_p = st.slider(
        "Top-P",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Nucleus sampling - cumulative probability threshold"
    )
    
    st.divider()
    
    # Model info
    st.markdown("**Model:** gemma2:2b")
    st.markdown("**Endpoint:** localhost:11434")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Function to call Ollama API
def get_ollama_response(prompt, chat_history):
    url = "http://localhost:11434/api/chat"
    
    # Prepare messages with history
    messages = []
    for msg in chat_history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})
    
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
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "❌ Error: Cannot connect to Ollama. Make sure Ollama is running on localhost:11434"
    except requests.exceptions.Timeout:
        return "❌ Error: Request timed out. Please try again."
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Chat input
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = get_ollama_response(prompt, st.session_state.messages[:-1])
            st.markdown(response)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
    💡 Tip: Adjust parameters in the sidebar to change response behavior
    </div>
    """,
    unsafe_allow_html=True
)