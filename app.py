import streamlit as st
import ollama

st.set_page_config(page_title="Local ChatGPT", page_icon="🤖")
st.title("🤖 My Local ChatGPT")

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Get model response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ollama.chat(
                model="gemma3:4b",
                messages=st.session_state.messages
            )
            reply = response["message"]["content"]
            st.write(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})