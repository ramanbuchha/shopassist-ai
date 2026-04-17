import streamlit as st
from agent import ask
import uuid

st.set_page_config(page_title="ShopAssist AI", layout="wide")

st.title("🛒 ShopAssist AI - E-Commerce Assistant")

# Sidebar
st.sidebar.title("About")
st.sidebar.write("""
This is an AI-powered E-commerce FAQ Assistant.

It can answer questions about:
- Shipping
- Returns
- Refunds
- Payments
- Orders
""")

# New conversation
if st.sidebar.button("New Conversation"):
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())

# Initialize session
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box
user_input = st.chat_input("Ask something...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Get response
    result = ask(user_input, thread_id=st.session_state.thread_id)
    answer = result["answer"]

    # Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)