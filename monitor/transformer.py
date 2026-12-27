"""Fine-tune RoBERTa (pretrained on tweets) for sentiment or complaint reason."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

BASE = "cardiffnlp/twitter-roberta-base-2021-124m"
MAX_LENGTH = 96


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def predict_probs(model, tokenizer, texts, batch_size=64):
    """Class probabilities. Sorting by length keeps padding, and so time, low."""
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros((len(texts), model.config.num_labels), dtype="float32")
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            batch = tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(model.device)
            probs[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()
    return probs


def train(splits, target, labels, save_to=None, seed=42, epochs=4, batch_size=32, lr=2e-5):
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)}, dtype=torch.float32).to(device())
    texts = splits["train"].clean.tolist()
    y_train = torch.tensor(splits["train"][target].map(labels.index).to_numpy())
    y_val = splits["val"][target].map(labels.index).to_numpy()
    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train.numpy())
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(texts) // batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    best_f1, best_state, history = -1, None, []
    for epoch in range(epochs):
        model.train()
        total = 0
        for idx in torch.randperm(len(texts)).split(batch_size):
            batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(model.device)
            loss = loss_fn(model(**batch).logits, y_train[idx].to(model.device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(idx)
        f1 = f1_score(y_val, predict_probs(model, tokenizer, splits["val"].clean).argmax(1), average="macro")
        history.append({"epoch": epoch + 1, "train_loss": total / len(texts), "val_f1": f1})
        print(f"roberta {target} seed {seed} epoch {epoch + 1}: loss {total / len(texts):.3f} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    result = {"val_f1": best_f1, "probs": predict_probs(model, tokenizer, splits["test"].clean), "history": history}
    if save_to:
        model.half().save_pretrained(save_to)  # half precision: 250 MB instead of 500 MB
        tokenizer.save_pretrained(save_to)
    return result
