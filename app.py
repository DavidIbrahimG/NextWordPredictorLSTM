import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the trained LSTM model
model = load_model('next_word_lstm.h5')

# Load the tokenizer
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# Function to predict the next word
def predict_next_word(model, tokenizer, text):
    token_list = tokenizer.texts_to_sequences([text])[0]

    # Ensure input length matches model
    max_sequence_len = model.input_shape[1]

    # Truncate if too long
    if len(token_list) > max_sequence_len:
        token_list = token_list[-max_sequence_len:]

    # Pad to match model input
    token_list = pad_sequences([token_list], maxlen=max_sequence_len, padding='pre')

    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=-1)[0]  # scalar

    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None


# Streamlit UI
st.title("Next Word Prediction with LSTM")
input_text = st.text_input("Enter a sequence of words", "To be or not to")
if st.button("Predict Next Word"):
    next_word = predict_next_word(model, tokenizer, input_text)
    st.write(f"Next word: **{next_word}**")
