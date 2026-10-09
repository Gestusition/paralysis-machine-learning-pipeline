from dataclasses import replace

import pytest
import torch

from paralysis_pipeline.model import ModelConfig, PhonemeDecoder
from paralysis_pipeline.train import TrainConfig, consistency_loss, ctc_loss, seed_everything


@pytest.fixture(autouse=True)
def seeded():
    seed_everything(TrainConfig(threads=1))


@pytest.mark.parametrize("architecture", ["gru", "asg", "tomris-fusion"])
def test_shapes_gradients_padding_and_causality(architecture):
    model = PhonemeDecoder(
        ModelConfig(architecture=architecture, hidden=16, layers=2, dropout=0, session_dropout=0), 2
    ).eval()
    x = torch.randn(2, 20, 512)
    lengths, sessions = torch.tensor([12, 20]), torch.tensor([0, 2])
    logits = model(x, lengths, sessions)
    assert logits.shape == (2, 20, 41)
    changed = x.clone()
    changed[0, 12:] = 1e4
    changed[1, 15:] = 1e4
    other = model(changed, lengths, sessions)
    torch.testing.assert_close(logits[0, :12], other[0, :12])
    torch.testing.assert_close(logits[1, :15], other[1, :15])
    # Batch composition and padded max length cannot alter the valid prefix.
    single = model(x[:1, :12], lengths[:1], sessions[:1])
    torch.testing.assert_close(logits[:1, :12], single, rtol=1e-4, atol=1e-6)
    loss = ctc_loss(logits, torch.tensor([[1, 1, 2], [2, 3, 0]]), lengths, torch.tensor([3, 2]))
    loss.backward()
    assert torch.isfinite(loss) and model.head.weight.grad.abs().sum() > 0
    assert model.session_affine.weight.grad[-1].count_nonzero() == 0


def test_ablations_and_session_dropout():
    model = PhonemeDecoder(
        ModelConfig(hidden=16, layers=2, array_gates=False, multiscale=False, session_dropout=0.99),
        1,
    ).train()
    out = model(torch.randn(4, 10, 512), torch.tensor([10] * 4), torch.tensor([0] * 4))
    assert torch.isfinite(out).all()
    assert [b.left for b in model.blocks] == [4, 4]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"architecture": "bad"},
        {"hidden": 9},
        {"hidden": 0},
        {"layers": 0},
        {"dropout": 1},
        {"session_dropout": -1},
    ],
)
def test_model_config_errors(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_forward_validation():
    with pytest.raises(ValueError, match="n_sessions"):
        PhonemeDecoder(ModelConfig(), 0)
    model = PhonemeDecoder(ModelConfig(hidden=8), 1)
    x, lengths, sessions = torch.zeros(1, 3, 512), torch.tensor([3]), torch.tensor([0])
    for args in [
        (x[..., :4], lengths, sessions),
        (x, torch.tensor([3, 3]), sessions),
        (x, torch.tensor([0]), sessions),
        (x, torch.tensor([4]), sessions),
        (x, lengths, torch.tensor([-1])),
        (x, lengths, torch.tensor([2])),
    ]:
        with pytest.raises(ValueError):
            model(*args)


def test_ctc_repeats_and_blank_validation():
    logits = torch.randn(1, 3, 41)
    with pytest.raises(ValueError, match="infeasible"):
        ctc_loss(logits, torch.tensor([[1, 1, 1]]), torch.tensor([3]), torch.tensor([3]))
    with pytest.raises(ValueError, match="nonblank"):
        ctc_loss(logits, torch.tensor([[0]]), torch.tensor([3]), torch.tensor([1]))
    with pytest.raises(ValueError, match="infeasible"):
        ctc_loss(logits, torch.tensor([[1]]), torch.tensor([3]), torch.tensor([0]))
    with pytest.raises(ValueError, match="nonblank"):
        ctc_loss(logits, torch.tensor([[41]]), torch.tensor([3]), torch.tensor([1]))


def test_consistency_ignores_padding_and_detaches_teacher():
    clean = torch.randn(1, 6, 41, requires_grad=True)
    noisy = clean.detach().clone().requires_grad_()
    loss = consistency_loss(clean, noisy, torch.tensor([3]))
    assert abs(loss.item()) < 1e-6
    changed = noisy.detach().clone()
    changed[:, 3:] += torch.randn_like(changed[:, 3:]) * 100
    assert abs(consistency_loss(clean, changed, torch.tensor([3])).item()) < 1e-6
    loss.backward()
    assert clean.grad is None and noisy.grad is not None


@pytest.mark.parametrize("architecture", ["gru", "asg", "tomris-fusion"])
def test_ctc_model_can_learn_known_neural_to_phoneme_mapping(architecture):
    model = PhonemeDecoder(
        ModelConfig(architecture=architecture, hidden=16, layers=1, dropout=0, session_dropout=0), 1
    )
    # Three distinct electrode patterns followed by blank separations.
    features = torch.zeros(1, 16, 512)
    for token in range(1, 4):
        features[:, (token - 1) * 5 : (token - 1) * 5 + 4, token * 32 : (token + 1) * 32] = 3
    lengths, sessions, labels = torch.tensor([16]), torch.tensor([0]), torch.tensor([[1, 2, 3]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    losses = []
    for _ in range(160):
        optimizer.zero_grad()
        loss = ctc_loss(model(features, lengths, sessions), labels, lengths, torch.tensor([3]))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    from paralysis_pipeline.evaluate import greedy_decode

    assert losses[-1] < losses[0] * 0.1
    assert greedy_decode(model(features, lengths, sessions), lengths) == [[1, 2, 3]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1},
        {"consistency_weight": float("inf")},
        {"device": "mps"},
        {"seed": -1},
        {"seed": 2**32},
    ],
)
def test_training_config_errors(kwargs):
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


def test_cuda_availability_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA requested"):
        seed_everything(replace(TrainConfig(), device="cuda"))


def test_cuda_gru_resume_rejects_hidden_dropout_state_before_device_access(tmp_path, monkeypatch):
    from paralysis_pipeline.train import train

    torch.save({"history": [{}], "stale": 0}, tmp_path / "last.pt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = TrainConfig(epochs=2, device="cuda")
    model = ModelConfig(architecture="gru", layers=2, dropout=0.2)
    with pytest.raises(ValueError, match="CUDA GRU dropout"):
        train(None, ["train"], ["val"], tmp_path, model, config, {}, resume=True)
    for supported in (
        replace(model, dropout=0),
        replace(model, layers=1),
        replace(model, architecture="tomris-preview"),
    ):
        with pytest.raises(ValueError, match="CUDA requested"):
            train(None, ["train"], ["val"], tmp_path, supported, config, {}, resume=True)
