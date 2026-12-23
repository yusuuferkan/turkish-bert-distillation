"""Teacher and students.

teacher     dbmdz/bert-base-turkish-cased, 12 layers, 110 M parameters
distilbert  dbmdz/distilbert-base-turkish-cased, 6 layers, 68 M (same vocabulary as the teacher)
bert4       the teacher cut to 4 layers, initialised from teacher layers 3, 6, 9 and 12 ("skip" init
            as in Patient KD), 53 M parameters, most of them in the embedding table
bilstm      2-layer BiLSTM over randomly initialised 300-d embeddings, 12 M parameters, no pre-training

Every model returns (logits, hidden_states). hidden_states is a list of (B, T, 768) tensors for the
transformer students and None for the BiLSTM; LAYER_MAP says which teacher layer each student layer
is trained to imitate when hidden-state distillation is on (index 0 is the embedding output).
"""
from __future__ import annotations

import copy

import torch
from torch import nn

TEACHER = "dbmdz/bert-base-turkish-cased"
DISTILBERT = "dbmdz/distilbert-base-turkish-cased"
BERT4_LAYERS = [2, 5, 8, 11]
LAYER_MAP = {
    "distilbert": [0, 2, 4, 6, 8, 10, 12],
    "bert4": [0, 3, 6, 9, 12],
}


class HFClassifier(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return out.logits, list(out.hidden_states)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 300, hidden: int = 256, layers: int = 2, dropout: float = 0.2,
                 n_classes: int = 2, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden, n_classes)

    def forward(self, input_ids, attention_mask):
        h, _ = self.rnn(self.drop(self.emb(input_ids)))
        m = attention_mask.unsqueeze(-1).bool()
        mx = h.masked_fill(~m, -1e4).max(1).values
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(torch.cat([mx, mean], -1))), None


def tokenizer(cache_dir="hf"):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TEACHER, cache_dir=cache_dir)


def build(name: str, cache_dir="hf", teacher_path: str | None = None) -> nn.Module:
    from transformers import AutoModelForSequenceClassification as Auto

    if name == "teacher":
        return HFClassifier(Auto.from_pretrained(teacher_path or TEACHER, num_labels=2, cache_dir=cache_dir))
    if name == "distilbert":
        return HFClassifier(Auto.from_pretrained(DISTILBERT, num_labels=2, cache_dir=cache_dir))
    if name == "bert4":
        full = Auto.from_pretrained(TEACHER, num_labels=2, cache_dir=cache_dir)  # pre-trained, not fine-tuned
        small = copy.deepcopy(full)
        small.bert.encoder.layer = nn.ModuleList(copy.deepcopy(full.bert.encoder.layer[i]) for i in BERT4_LAYERS)
        small.config.num_hidden_layers = len(BERT4_LAYERS)
        return HFClassifier(small)
    if name == "bilstm":
        tok = tokenizer(cache_dir)
        return BiLSTMClassifier(tok.vocab_size, pad_id=tok.pad_token_id)
    raise KeyError(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
