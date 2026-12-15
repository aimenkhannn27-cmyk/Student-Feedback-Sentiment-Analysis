
import json
import re
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# -------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Student Feedback Sentiment Analysis",
    page_icon="📚",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Check required files
required_files = [
    MODEL_DIR / "rnn_model.pth",
    MODEL_DIR / "lstm_model.pth",
    MODEL_DIR / "vocabulary.json",
    MODEL_DIR / "config.json"
]

missing_files = [
    str(file.name)
    for file in required_files
    if not file.exists()
]

if missing_files:
    st.error("Required model files are missing:")
    st.write(missing_files)
    st.stop()


# Load configuration and vocabulary from models folder
with open(MODEL_DIR / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

with open(MODEL_DIR / "vocabulary.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)


MAX_LENGTH = config["max_length"]
EMBEDDING_DIM = config["embedding_dim"]
HIDDEN_DIM = config["hidden_dim"]
PAD_IDX = config["padding_index"]
UNK_IDX = config["unknown_index"]

DEVICE = torch.device("cpu")

# Verify vocabulary size
if len(vocab) != config["vocab_size"]:
    st.error("Vocabulary size does not match the model configuration.")
    st.stop()


# -------------------------------------------------
# 2. RNN MODEL
# -------------------------------------------------

class BasicRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh"
        )

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.rnn(packed)

        logits = self.fc(hidden[-1])

        return logits.squeeze(1)


# -------------------------------------------------
# 3. LSTM MODEL
# -------------------------------------------------

class LSTMModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        logits = self.fc(hidden[-1])

        return logits.squeeze(1)


# -------------------------------------------------
# 4. TEXT PREPROCESSING
# -------------------------------------------------

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]",
        str(text).lower()
    )


def encode_text(text):

    tokens = tokenize(text)

    if not tokens:
        tokens = ["<UNK>"]

    token_ids = [
        vocab.get(token, UNK_IDX)
        for token in tokens
    ]

    token_ids = token_ids[:MAX_LENGTH]

    actual_length = len(token_ids)

    padding_needed = MAX_LENGTH - actual_length

    token_ids += [PAD_IDX] * padding_needed

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    length_tensor = torch.tensor(
        [actual_length],
        dtype=torch.long
    )

    return input_tensor, length_tensor


# -------------------------------------------------
# 5. LOAD TRAINED MODELS
# -------------------------------------------------

@st.cache_resource
def load_models():

    vocab_size = config["vocab_size"]

    rnn = BasicRNN(
        vocab_size,
        EMBEDDING_DIM,
        HIDDEN_DIM
    ).to(DEVICE)

    lstm = LSTMModel(
        vocab_size,
        EMBEDDING_DIM,
        HIDDEN_DIM
    ).to(DEVICE)

    rnn_weights = torch.load(
        MODEL_DIR / "rnn_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    lstm_weights = torch.load(
        MODEL_DIR / "lstm_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    rnn.load_state_dict(rnn_weights)
    lstm.load_state_dict(lstm_weights)

    rnn.eval()
    lstm.eval()

    return rnn, lstm


# -------------------------------------------------
# 6. PREDICTION FUNCTION
# -------------------------------------------------

def predict_sentiment(text, model_name, models):

    rnn, lstm = models

    input_tensor, lengths = encode_text(text)

    model = rnn if model_name == "RNN" else lstm

    with torch.no_grad():

        logits = model(input_tensor, lengths)

        probability = torch.sigmoid(logits).item()

    if probability >= 0.5:

        sentiment = "Positive"
        confidence = probability * 100

    else:

        sentiment = "Negative"
        confidence = (1 - probability) * 100

    return sentiment, confidence


# -------------------------------------------------
# 7. STREAMLIT INTERFACE
# -------------------------------------------------

st.title("📚 Student Feedback Sentiment Analysis")

st.write(
    "Analyze student feedback using trained RNN and LSTM deep learning models."
)

st.info(
    "Enter student feedback below and select a model to predict its sentiment."
)

feedback = st.text_area(
    "Enter Student Feedback",
    placeholder="Example: The teacher explains concepts clearly and the course is very helpful.",
    height=150
)

model_choice = st.selectbox(
    "Select Deep Learning Model",
    ["RNN", "LSTM"]
)


if st.button("Predict Sentiment", type="primary"):

    if not feedback.strip():

        st.warning("Please enter some feedback first.")

    else:

        try:

            models = load_models()

            sentiment, confidence = predict_sentiment(
                feedback,
                model_choice,
                models
            )

            st.subheader("Prediction Result")

            if sentiment == "Positive":

                st.success("Sentiment: Positive 😊")

            else:

                st.error("Sentiment: Negative")

            st.metric(
                "Model Score",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Model score is the model's output confidence estimate; "
                "it is not a calibrated probability."
            )

            st.caption(f"Model used: {model_choice}")

        except Exception as e:

            st.error(f"Prediction error: {e}")

            st.info(
                "Please check that the model files and configuration "
                "are in the correct folder."
            )


st.divider()

st.caption(
    "Student Feedback Sentiment Analysis | RNN & LSTM"
)
