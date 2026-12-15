import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from torch.nn.utils.rnn import pack_padded_sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
PUBLIC_DIR = ROOT_DIR / "public"
DEVICE = torch.device("cpu")

required_files = [
    MODEL_DIR / "rnn_model.pth",
    MODEL_DIR / "lstm_model.pth",
    MODEL_DIR / "vocabulary.json",
    MODEL_DIR / "config.json",
]
missing = [p.name for p in required_files if not p.exists()]
if missing:
    raise RuntimeError(
        "Missing model files in models/: " + ", ".join(missing)
    )

with open(MODEL_DIR / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)
with open(MODEL_DIR / "vocabulary.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

MAX_LENGTH = int(config["max_length"])
EMBEDDING_DIM = int(config["embedding_dim"])
HIDDEN_DIM = int(config["hidden_dim"])
PAD_IDX = int(config["padding_index"])
UNK_IDX = int(config["unknown_index"])

if len(vocab) != int(config["vocab_size"]):
    raise RuntimeError("Vocabulary size does not match config.json")


class BasicRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_IDX
        )
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh",
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.rnn(packed)
        logits = self.fc(hidden[-1])
        return logits.squeeze(1)


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_IDX
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        logits = self.fc(hidden[-1])
        return logits.squeeze(1)


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]", str(text).lower())


def encode_text(text):
    tokens = tokenize(text)
    if not tokens:
        tokens = ["<UNK>"]
    token_ids = [vocab.get(token, UNK_IDX) for token in tokens]
    token_ids = token_ids[:MAX_LENGTH]
    actual_length = len(token_ids)
    token_ids += [PAD_IDX] * (MAX_LENGTH - actual_length)
    x = torch.tensor([token_ids], dtype=torch.long)
    lengths = torch.tensor([actual_length], dtype=torch.long)
    return x, lengths


@lru_cache(maxsize=1)
def load_models():
    vocab_size = int(config["vocab_size"])
    rnn = BasicRNN(vocab_size, EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)
    lstm = LSTMModel(vocab_size, EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)

    rnn_weights = torch.load(
        MODEL_DIR / "rnn_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    lstm_weights = torch.load(
        MODEL_DIR / "lstm_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    rnn.load_state_dict(rnn_weights)
    lstm.load_state_dict(lstm_weights)
    rnn.eval()
    lstm.eval()
    return rnn, lstm


app = FastAPI(title="Student Feedback Sentiment Analysis")


class PredictionRequest(BaseModel):
    feedback: str
    model: Literal["RNN", "LSTM"] = "LSTM"


@app.get("/")
def home():
    page = PUBLIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found")
    return FileResponse(page)


@app.get("/api/health")
def health():
    return {"status": "ok", "models": ["RNN", "LSTM"]}


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    feedback = payload.feedback.strip()
    if not feedback:
        raise HTTPException(status_code=400, detail="Please enter feedback.")

    try:
        rnn, lstm = load_models()
        model = rnn if payload.model == "RNN" else lstm
        x, lengths = encode_text(feedback)

        with torch.no_grad():
            logits = model(x, lengths)
            probability = torch.sigmoid(logits).item()

        if probability >= 0.5:
            sentiment = "Positive"
            score = probability * 100
        else:
            sentiment = "Negative"
            score = (1 - probability) * 100

        return {
            "sentiment": sentiment,
            "score": round(score, 2),
            "model": payload.model,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
