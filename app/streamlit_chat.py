"""Browser chat for the local customer support model."""
import os

import httpx
import streamlit as st

from app.chatbot import API_URL, ask_model

st.set_page_config(page_title="Customer Support", page_icon="💬")
st.title("Customer Support")
st.caption("Ask about orders, delivery, returns, or your account.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("New chat", disabled=not st.session_state.messages):
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Type your question")
if question and question.strip():
    user_message = {"role": "user", "content": question.strip()}
    with st.chat_message("user"):
        st.markdown(user_message["content"])

    with st.chat_message("assistant"):
        try:
            with st.spinner("Writing a reply…"):
                reply = ask_model(
                    [*st.session_state.messages, user_message],
                    url=os.environ.get("SUPPORT_API_URL", API_URL),
                    max_tokens=256,
                )
        except httpx.RequestError:
            st.error("Could not reach the model. Check that the local vLLM server is running and try again.")
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 400:
                st.error("The model rejected this request. Try a shorter message or start a new chat.")
            else:
                st.error(f"The model server returned HTTP {error.response.status_code}. Try again.")
        else:
            if reply and reply.strip():
                st.markdown(reply)
                st.session_state.messages.extend([
                    user_message, {"role": "assistant", "content": reply},
                ])
                st.rerun()
            else:
                st.error("The model returned an empty reply. Try rephrasing your question.")
