import numpy as np
import pytest
import torch

from tbkd import distill
from tbkd.data import Encoded, stratified_holdout
from tbkd.metrics import ece, f1_per_class, scores
from tbkd.models import BiLSTMClassifier, LAYER_MAP


def test_macro_f1_and_scores():
    gold = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 0])
    f = f1_per_class(pred, gold)
    assert f == pytest.approx([2 * 2 / (2 * 2 + 1 + 1), 2 * 1 / (2 * 1 + 1 + 1)])
    logits = torch.tensor([[2.0, 0], [2, 0], [0, 2], [0, 2], [2, 0]])
    s = scores(logits, gold)
    assert s["macro_f1"] == pytest.approx(np.mean(f)) and s["accuracy"] == 0.6


def test_ece_zero_when_confidence_matches_accuracy():
    probs = np.array([[1.0, 0.0]] * 10)
    assert ece(probs, np.zeros(10, int)) == pytest.approx(0)
    assert ece(probs, np.array([0] * 5 + [1] * 5)) == pytest.approx(0.5)


def test_kd_is_zero_when_student_copies_teacher():
    t = torch.randn(8, 2)
    assert distill.kd_logits(t.clone(), t, 2.0).item() == pytest.approx(0, abs=1e-6)
    assert distill.kd_logits(torch.zeros(8, 2), t, 2.0).item() > 0


def test_hidden_mse_ignores_padding():
    mask = torch.tensor([[1, 1, 0]])
    s = [torch.zeros(1, 3, 4)]
    t = [torch.zeros(1, 3, 4), torch.zeros(1, 3, 4)]
    t[1][0, 2] = 100.0  # only the padded position differs
    assert distill.hidden_mse(s, t, [1], mask).item() == 0
    t[1][0, 0] = 1.0
    assert distill.hidden_mse(s, t, [1], mask).item() == pytest.approx(4 / 8)


def test_loss_modes():
    logits, y = torch.randn(4, 2, requires_grad=True), torch.tensor([0, 1, 0, 1])
    ce, parts = distill.loss("ce", logits, y)
    assert set(parts) == {"ce"}
    total, parts = distill.loss("kd", logits, y, t_logits=torch.randn(4, 2), alpha=0.5)
    assert total.item() == pytest.approx(0.5 * parts["ce"] + 0.5 * parts["kd"], rel=1e-5)
    total.backward()
    assert logits.grad is not None


def test_layer_maps_cover_teacher_depth():
    assert LAYER_MAP["distilbert"][-1] == 12 and len(LAYER_MAP["distilbert"]) == 7  # embeddings + 6 layers
    assert LAYER_MAP["bert4"] == [0, 3, 6, 9, 12]


def test_holdout_is_stratified_and_seeded():
    y = np.array([0] * 900 + [1] * 100)
    a, b = stratified_holdout(y, 0.1, 0), stratified_holdout(y, 0.1, 0)
    assert np.array_equal(a, b) and len(a) == 100 and (y[a] == 1).sum() == 10


def test_bilstm_and_batches_trim_padding():
    enc = Encoded(torch.randint(1, 50, (5, 16)), torch.tensor([[1] * 3 + [0] * 13] * 4 + [[1] * 6 + [0] * 10]),
                  torch.tensor([0, 1, 0, 1, 0]))
    ids, mask, y, j = next(enc.batches(4))
    assert ids.shape == (4, 3)
    m = BiLSTMClassifier(50, emb=8, hidden=8)
    logits, h = m(ids, mask)
    assert logits.shape == (4, 2) and h is None
