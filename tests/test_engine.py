"""Engine invariants, checked on a tiny randomly initialised model (no download)."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from lesion.engine import Engine


class ByteTok:
    """Minimal byte-level tokenizer stand-in."""
    eos_token_id = 0
    chat_template = None

    def __call__(self, text, return_tensors="pt", **_):
        ids = torch.tensor([[1 + b for b in text.encode()][:64] or [1]])
        return type("Enc", (), {"input_ids": ids})

    def decode(self, ids, skip_special_tokens=True):
        return bytes(max(i - 1, 0) for i in ids if i).decode("latin-1")


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=257, n_positions=128, n_embd=32, n_layer=4, n_head=2, initializer_range=0.2)).eval()
    eng = Engine("cpu")
    eng._adopt(model, ByteTok(), "tiny-random")
    return eng


def run(engine, **kw):
    events = []
    engine.run("hello there", events.append, max_tokens=12, temperature=0.8, seed=7, **kw)
    return [e for e in events if e["t"] == "tok"], events[-1]


def test_no_lesion_means_no_divergence(engine):
    engine.set_cuts([])
    toks, end = run(engine)
    assert end["mean_kl"] < 1e-3 and end["agree"] == 1.0
    assert [t["p"]["s"] for t in toks if "p" in t] == [t["c"]["s"] for t in toks if "c" in t]


def test_lesion_diverges_and_leaves_control_alone(engine):
    engine.set_cuts([])
    base, _ = run(engine)
    engine.set_cuts([[0, 1, 1], [1, 1, 1]])
    toks, end = run(engine)
    engine.set_cuts([])
    assert end["mean_kl"] > 0.01
    assert [t["c"]["s"] for t in toks if "c" in t] == [t["c"]["s"] for t in base if "c" in t]
    assert len(toks[0]["lens"]) == engine.n_layers == len(toks[0]["upd"])


def test_removed_layer_does_no_work(engine):
    engine.set_cuts([[2, 1, 1]])
    toks, _ = run(engine)
    engine.set_cuts([])
    assert toks[0]["upd"][2] == 0.0


def test_sweep_shape(engine):
    events = []
    engine.sweep("hello there", events.append, answer_tokens=8, chunk=3)
    result = events[-1]
    assert result["t"] == "sweep"
    for mode in ("attn", "mlp", "both"):
        assert len(result["kl"][mode]) == engine.n_layers
        assert all(v >= 0 for v in result["kl"][mode])
    assert engine._attn_keep == [None] * engine.n_layers


def test_steering_changes_only_the_patient(engine):
    engine.set_cuts([])
    base, _ = run(engine)
    engine.set_steer("aaaa bbbb\ncccc", "zzzz yyyy\nxxxx", 1.0)
    toks, end = run(engine)
    engine.set_steer("", "", 0.0)
    assert end["mean_kl"] > 0
    assert [t["c"]["s"] for t in toks if "c" in t] == [t["c"]["s"] for t in base if "c" in t]
