"""Bidirectional LSTM and GRU classifiers on top of GloVe Twitter word vectors."""
import re
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .data import ROOT, label_trust

GLOVE_CACHE = ROOT / "data" / "glove_vocab.npz"
TOKEN = re.compile(r"<\w+>|\w+|[^\w\s]")


def tokenize(clean):
    """Tokenise cleaned text the way the GloVe Twitter vectors expect."""
    text = clean.lower().replace("’", "'")
    text = text.replace("@user", " <user> ")
    text = re.sub(r"\bhttp\b", " <url> ", text)
    text = text.replace("#", " <hashtag> ")
    text = re.sub(r"\d[\d:.,]*", " <number> ", text)
    text = re.sub(r"(\w)\1{2,}", r"\1\1", text)
    return TOKEN.findall(text) or ["<unk>"]


def build_vocab(texts, min_count=2):
    counts = Counter(token for text in texts for token in tokenize(text))
    words = sorted(w for w, n in counts.items() if n >= min_count and w != "<unk>")
    return {w: i for i, w in enumerate(["<pad>", "<unk>", *words])}


def glove_matrix(vocab):
    """Embedding matrix for the vocabulary. The 390 MB download happens once."""
    words = np.array(list(vocab), dtype=str)
    if GLOVE_CACHE.exists():
        cached = np.load(GLOVE_CACHE)
        if np.array_equal(cached["words"], words):
            return cached["matrix"], cached["found"]
    import gensim.downloader
    vectors = gensim.downloader.load("glove-twitter-100")
    found = np.array([w in vectors for w in words])
    matrix = np.random.default_rng(0).normal(0, 0.1, (len(words), 100)).astype("float32")
    for i in np.flatnonzero(found):
        matrix[i] = vectors[words[i]]
    matrix[0] = 0
    np.savez(GLOVE_CACHE, words=words, matrix=matrix, found=found)
    return matrix, found


class RNNClassifier(nn.Module):
    def __init__(self, kind, matrix, n_labels, hidden=128, dropout=0.4, layers=1, pooling="max",
                 freeze=False):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.as_tensor(matrix), freeze=freeze, padding_idx=0)
        cell = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = cell(matrix.shape[1], hidden, num_layers=layers, dropout=dropout if layers > 1 else 0,
                        batch_first=True, bidirectional=True)
        self.pooling = pooling
        self.attention = nn.Linear(hidden * 2, 1) if pooling == "attention" else None
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden * 2, n_labels)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.dropout(self.embedding(ids)), lengths,
                                      batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.rnn(packed)[0], batch_first=True)
        padding = (torch.arange(states.shape[1]) >= lengths[:, None])[:, :, None]
        if self.pooling == "attention":
            scores = self.attention(torch.tanh(states)).masked_fill(padding, float("-inf"))
            pooled = (states * scores.softmax(dim=1)).sum(dim=1)
        else:
            pooled = states.masked_fill(padding, float("-inf")).max(dim=1).values
        return self.output(self.dropout(pooled))


def encode(texts, vocab):
    return [torch.tensor([vocab.get(t, 1) for t in tokenize(text)]) for text in texts]


def predict_probs(model, sequences, batch_size=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i + batch_size]
            logits = model(pad_sequence(batch, batch_first=True), torch.tensor([len(s) for s in batch]))
            out.append(logits.softmax(-1))
    return torch.cat(out).numpy()


def train(splits, target, labels, kind, seed=42, epochs=15, patience=3, batch_size=64,
          trust_labels=False, balance=True, **model_options):
    torch.manual_seed(seed)
    vocab = build_vocab(splits["train"].clean)
    matrix, _ = glove_matrix(vocab)
    model = RNNClassifier(kind, matrix, len(labels), **model_options)
    x = {k: encode(v.clean, vocab) for k, v in splits.items()}
    y = {k: v[target].map(labels.index).to_numpy() for k, v in splits.items()}
    y_train = torch.as_tensor(y["train"])
    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y["train"])
    weights = torch.tensor(weights if balance else np.ones(len(labels)), dtype=torch.float32)
    trust = torch.tensor(label_trust(splits["train"], target)) if trust_labels else torch.ones(len(y_train))
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-3)

    best_f1, best_state, history = -1, None, []
    for epoch in range(epochs):
        model.train()
        total = 0
        for idx in torch.randperm(len(y_train)).split(batch_size):
            batch = [x["train"][i] for i in idx]
            logits = model(pad_sequence(batch, batch_first=True), torch.tensor([len(s) for s in batch]))
            importance = weights[y_train[idx]] * trust[idx]
            loss = (cross_entropy(logits, y_train[idx], reduction="none") * importance).sum() / importance.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
        val_probs = predict_probs(model, x["val"])
        f1 = f1_score(y["val"], val_probs.argmax(1), average="macro")
        history.append({"epoch": epoch + 1, "train_loss": total / len(y_train), "val_f1": f1})
        print(f"{kind} seed {seed} epoch {epoch + 1}: loss {total / len(y_train):.3f} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best_f1, best_val, best_state = f1, val_probs, {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch + 1 - max(history, key=lambda h: h["val_f1"])["epoch"] >= patience:
            break
    model.load_state_dict(best_state)
    return {"val_f1": best_f1, "probs": predict_probs(model, x["test"]), "history": history, "val_probs": best_val}
