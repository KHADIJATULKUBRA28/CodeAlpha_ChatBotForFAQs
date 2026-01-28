import streamlit as st
from chatbot import chatbot_response, suggest_questions

# Page configuration
st.set_page_config(page_title="Smart AI FAQ Chatbot", layout="centered")

st.title("🤖 Smart AI-Powered FAQ Chatbot")
st.write("Ask questions related to **AI, Machine Learning, NLP, Deep Learning, and Chatbots**.")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
user_input = st.chat_input("Type your question here...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Get bot response
    response = chatbot_response(user_input)

    if response:
        bot_reply = response
    else:
        suggestions = suggest_questions()
        bot_reply = (
            "I'm not confident about that question.\n\n"
            "**You can try asking:**\n"
            + "\n".join([f"- {q}" for q in suggestions])
        )

    # Show bot message
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.write(bot_reply)
