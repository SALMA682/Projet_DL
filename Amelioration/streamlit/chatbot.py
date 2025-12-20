import streamlit as st
import requests
import json
import os

PROMPT_FOLDER = "prompts"

def load_prompts():
    """Charge tous les prompts .md et .json du dossier prompts/"""
    prompts = {}

    if not os.path.exists(PROMPT_FOLDER):
        os.makedirs(PROMPT_FOLDER)

    for filename in os.listdir(PROMPT_FOLDER):
        path = os.path.join(PROMPT_FOLDER, filename)

        if filename.endswith(".md"):
            with open(path, "r", encoding="utf-8") as f:
                prompts[filename] = f.read()

        elif filename.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                prompts[filename] = data.get("prompt", "")

    return prompts


def show():
    st.header("💬 Chatbot avec Prompt Engineering + Fichiers externes")

    # ---------- Charger les prompts ----------
    loaded_prompts = load_prompts()
    prompt_names = ["Zero-Shot (Par défaut)"] + list(loaded_prompts.keys())

    with st.sidebar:
        st.subheader("🧠 Prompt Engineering")

        selected_prompt = st.selectbox(
            "Sélectionnez un prompt",
            prompt_names
        )

        st.caption("📂 Les fichiers .md ou .json dans le dossier /prompts sont automatiquement détectés.")

        # Contenu du prompt
        if selected_prompt == "Zero-Shot (Par défaut)":
            system_prompt = "You are a helpful and concise AI assistant."
        else:
            system_prompt = loaded_prompts[selected_prompt]

        # Permettre d’éditer le prompt chargé
        system_prompt = st.text_area("System Prompt éditable", system_prompt, height=200)

        st.divider()
        st.subheader("⚙️ Paramètres du modèle")

        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
        max_tokens = st.slider("Max Tokens", 50, 4096, 512, 50)
        top_k = st.slider("Top-K", 1, 100, 40)
        top_p = st.slider("Top-P", 0.0, 1.0, 0.9, 0.05)

        st.divider()
        if st.button("🗑️ Effacer l'historique", use_container_width=True):
            st.session_state.chatbot_messages = []
            st.rerun()

    # ----------- Historique -----------
    if "chatbot_messages" not in st.session_state:
        st.session_state.chatbot_messages = []

    for msg in st.session_state.chatbot_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ----------- Input utilisateur -----------
    if user_prompt := st.chat_input("Posez votre question..."):

        st.session_state.chatbot_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Réflexion en cours..."):
                response = get_ollama_response(
                    user_prompt,
                    st.session_state.chatbot_messages[:-1],
                    system_prompt,
                    temperature,
                    max_tokens,
                    top_k,
                    top_p
                )
                st.markdown(response)

        st.session_state.chatbot_messages.append({"role": "assistant", "content": response})


def get_ollama_response(prompt, chat_history, system_prompt, temperature, max_tokens, top_k, top_p):
    url = "http://localhost:11434/api/chat"

    # Messages préparés
    messages = [{"role": "system", "content": system_prompt}]

    for m in chat_history:
        messages.append({"role": m["role"], "content": m["content"]})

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
        r = requests.post(url, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["message"]["content"]

    except Exception as e:
        return f"❌ Erreur: {str(e)}"
