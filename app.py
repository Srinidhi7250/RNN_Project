import os
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Page Configuration (Must be the first Streamlit command executed)
st.set_page_config(
    page_title="RNN Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# 2. Inject Custom Theme CSS Styling
def load_css(file_name):
    if os.path.exists(file_name):
        with open(file_name, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# 3. Path Configurations for Streamlit Environment
MODEL_PATH = os.path.join("models", "rnn_model.h5")
TOKENIZER_PATH = os.path.join("models", "tokenizer.pkl")

# 4. Cached Resource Loading (Prevents asset reloading on user keystrokes)
@st.cache_resource
def load_rnn_assets():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        return None, None
    
    # Load Keras Recurrent Neural Network
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Load Saved NLP Tokenizer dictionary
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
        
    return model, tokenizer

model, tokenizer = load_rnn_assets()

# --- Main Application User Interface ---
st.title("🎬 Movie Review Sentiment Analyzer")
st.markdown("Type a movie review below to see if the **Recurrent Neural Network (RNN)** classifies it as Positive or Negative.")

# Infrastructure validation check
if model is None or tokenizer is None:
    st.error("⚠️ Model or Tokenizer files missing! Please execute `implementation/train_model.py` locally first to generate your neural network artifacts.")
    st.stop()

st.write("---")

# 5. User Text Input Window
st.subheader("Enter Your Review")
user_review = st.text_area(
    label="Share your thoughts about the film:",
    placeholder="Type your review here... (e.g., 'The cinematography was brilliant and the acting was top notch!')",
    height=150
)

# 6. Prediction Logic Execution Execution Block
if st.button("Analyze Review Sentiment"):
    if user_review.strip() == "":
        st.warning("Please type a valid text review before running analytics.")
    else:
        with st.spinner("Processing text sequences through recurrent memory layers..."):
            
            # Text Processing Pipeline (Must perfectly match your train_model parameters)
            MAX_LEN = 150
            
            # Step A: Transform input string text into sequence tokens
            review_seq = tokenizer.texts_to_sequences([user_review])
            
            # Step B: Pad sequences to standard network shape
            review_padded = pad_sequences(review_seq, maxlen=MAX_LEN, padding='post', truncating='post')
            
            # Step C: Execute inference model pipeline
            prediction_prob = model.predict(review_padded)[0][0]
            prediction_percentage = prediction_prob * 100
            
            st.write("### Analysis Breakdown")
            
            # Step D: Render visual output containers via style.css targets
            if prediction_prob >= 0.5:
                st.markdown(
                    f"""
                    <div class="prediction-card sentiment-positive">
                        <h3>🎉 Positive Sentiment Detected</h3>
                        <p>The Recurrent Neural Network is <strong>{prediction_percentage:.2f}%</strong> confident that this review is positive.</p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="prediction-card sentiment-negative">
                        <h3>⚠️ Negative Sentiment Detected</h3>
                        <p>The Recurrent Neural Network is <strong>{(100 - prediction_percentage):.2f}%</strong> confident that this review is negative (Positive Score: {prediction_percentage:.2f}%).</p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )

# Sidebar System Architecture Metadata Layout
st.sidebar.markdown("### Model Specifications")
st.sidebar.info(
    "**Architecture Type:** RNN (SimpleRNN)\n\n"
    "**Sequence Length:** 150 words\n\n"
    "**Vocabulary Limit:** 10,000 words\n\n"
    "**Target Dataset:** IMDB Movie Reviews"
)