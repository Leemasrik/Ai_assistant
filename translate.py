import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import re

# Load model and tokenizer
model_name = "Meher2006/english-to-telugu-model"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Clean decoded translation by replacing '▁' with space and normalizing spaces
def clean_translation(text):
    text = text.replace("▁", " ")       # Replace SentencePiece word start token with space
    text = re.sub(r'\s+', ' ', text)    # Replace multiple spaces with one space
    return text.strip()                  # Remove leading/trailing spaces

# Translation function
def translate(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    outputs = model.generate(**inputs, max_length=128)
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    cleaned = clean_translation(decoded)
    return cleaned

# Streamlit UI setup
st.set_page_config(page_title="English to Telugu Chatbot", layout="centered")
st.title("💬 English to Telugu Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Type your message in English...", key="input")

if user_input:
    telugu_translation = translate(user_input)
    st.session_state.chat_history.append(("🧑‍💬 You", user_input))
    st.session_state.chat_history.append(("🤖 Bot", telugu_translation))

for speaker, message in st.session_state.chat_history:
    with st.chat_message(speaker):
        st.markdown(f"**{speaker}:** {message}")
