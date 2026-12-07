import pytest
import torch

from src.models.urlnet import CharWordAggregator, MultiConvMaxPool, build_urlnet, count_parameters
from src.preprocessing.tokenization import URLNetVocab
from src.training.torch_data import Collate

URLS = ["http://example.com/login.php?id=1", "https://a.b.example.org/x/y/z", "http://1.2.3.4/a", "http://q.co"]


def _batch(fixed=False):
    v = URLNetVocab().fit(URLS)
    items = [(v.encode(u), i % 2) for i, u in enumerate(URLS)]
    return v, Collate(fixed_length=fixed)(items)


@pytest.mark.parametrize("agg", CharWordAggregator.MODES)
def test_aggregators_output_shape(agg):
    a = CharWordAggregator(agg, 16, cnn_filters=4, cnn_kernel_sizes=(2, 3, 4), gru_hidden=5)
    e = torch.randn(7, 9, 16)
    mask = torch.zeros(7, 9, dtype=torch.bool)
    for i in range(7):
        mask[i, : i + 1] = True  # includes words shorter than the largest kernel
    out = a(e, mask)
    assert out.shape == (7, 16) and torch.isfinite(out).all()


def test_sum_aggregator_is_order_free_cnn_is_not():
    torch.manual_seed(0)
    e = torch.randn(1, 6, 8)
    perm = e[:, torch.tensor([5, 3, 1, 0, 2, 4])]
    mask = torch.ones(1, 6, dtype=torch.bool)
    s = CharWordAggregator("sum", 8)
    c = CharWordAggregator("cnn", 8, cnn_filters=6, cnn_kernel_sizes=(2, 3))
    assert torch.allclose(s(e, mask), s(perm, mask), atol=1e-6)
    assert not torch.allclose(c(e, mask), c(perm, mask), atol=1e-4)


def test_masked_pooling_independent_of_padding():
    torch.manual_seed(0)
    m = MultiConvMaxPool(8, 5, [3, 4])
    x = torch.randn(2, 10, 8)
    lengths = torch.tensor([10, 4])
    full = m(x, lengths)
    x2 = torch.cat([x, torch.randn(2, 7, 8)], 1)  # extra (garbage) padding positions
    assert torch.allclose(full, m(x2, lengths), atol=1e-6)


@pytest.mark.parametrize("emb_mode", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("agg", ["sum", "cnn"])
@pytest.mark.parametrize("fixed", [False, True])
def test_urlnet_forward_dimensions(emb_mode, agg, fixed):
    v, b = _batch(fixed)
    cfg = {"emb_mode": emb_mode, "emb_dim": 8, "num_filters": 4, "aggregator": agg, "agg_cnn_filters": 3,
           "hidden_sizes": [16, 8], "branch_dim": 16, "masked_pooling": not fixed}
    m = build_urlnet(cfg, v.n_chars, v.n_words)
    logits = m(b)
    assert logits.shape == (len(URLS), 2)
    p = m.predict_proba(b)
    assert p.shape == (len(URLS),) and ((p >= 0) & (p <= 1)).all()
    if fixed:
        assert b["char_ids"].shape[1] == 200 and b["word_ids"].shape[1] == 200 and b["sub_ids"].shape[2] == 20


def test_original_urlnet_shapes_and_params():
    v, b = _batch()
    m = build_urlnet({"emb_mode": 5, "aggregator": "sum"}, v.n_chars, v.n_words)
    # pooled features: 4 filter sizes x 256 = 1024 per branch, FC to 512 each, concat 1024
    assert m.word_conv.out_dim == 1024 and m.char_conv.out_dim == 1024
    assert m.head[0].in_features == 1024
    assert [l.out_features for l in m.head if isinstance(l, torch.nn.Linear)] == [512, 256, 128, 2]
    pc = count_parameters(m)
    assert pc["total"] == pc["trainable"] > 0


@pytest.mark.parametrize("agg", CharWordAggregator.MODES)
def test_word_representation_independent_of_batch_padding(agg):
    """Length-bucketed character processing must give the same result as one URL alone."""
    torch.manual_seed(0)
    v, b = _batch()
    m = build_urlnet({"emb_mode": 5, "emb_dim": 8, "num_filters": 4, "aggregator": agg, "agg_cnn_filters": 3,
                      "hidden_sizes": [8], "branch_dim": 8}, v.n_chars, v.n_words).eval()
    full = m(b)
    for i, u in enumerate(URLS):
        single = Collate()([(v.encode(u), 0)])
        assert torch.allclose(m(single)[0], full[i], atol=1e-5)


def test_padding_embedding_rows_are_zero():
    v, _ = _batch()
    m = build_urlnet({"emb_mode": 5}, v.n_chars, v.n_words)
    assert torch.count_nonzero(m.word_emb.weight[0]) == 0 and torch.count_nonzero(m.subword_emb.weight[0]) == 0
