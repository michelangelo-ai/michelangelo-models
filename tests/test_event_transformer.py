import pytest
import torch
from torch.testing import assert_close

from michelangelo_models.architectures.foundation.event_transformer import (
    EventTransformer,
    NextItemHead,
)


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return EventTransformer(8, 3, d_model=16, max_length=4, dropout=0).eval()


@torch.no_grad()
def test_future_events_and_absolute_time_do_not_change_prefix(encoder):
    items = torch.tensor([[1, 2, 3], [1, 2, 7]])
    types = torch.tensor([[1, 2, 1], [1, 2, 3]])
    times = torch.tensor([[0, 2000, 3000], [1000, 3000, 900000]])
    states = encoder(items, types, times)
    assert_close(states[0, :2], states[1, :2])
    prefix = encoder.encode(items[:, :2], types[:, :2], times[:, :2])
    assert_close(states[:, 1], prefix)


def test_event_type_and_elapsed_time_affect_state(encoder):
    items = torch.tensor([[2, 3], [2, 3], [2, 3]])
    types = torch.tensor([[1, 1], [1, 2], [1, 1]])
    times = torch.tensor([[0, 100], [0, 100], [0, 10000]])
    states = encoder.encode(items, types, times)
    assert not torch.allclose(states[0], states[1])
    assert not torch.allclose(states[0], states[2])


@torch.no_grad()
def test_last_state_ignores_padding_in_a_mixed_length_batch(encoder):
    items = torch.tensor([[1, 0, 0], [1, 2, 3]])
    types = torch.tensor([[2, 0, 0], [1, 1, 1]])
    times = torch.tensor([[5000, 42, 0], [0, 10, 20]])
    states = encoder(items, types, times)
    assert states[0, 1:].count_nonzero() == 0
    last = encoder.encode(items, types, times)
    assert_close(last[0], encoder(items[:1, :1], types[:1, :1], times[:1, :1])[0, 0])
    assert_close(last[1], states[1, -1])


@pytest.mark.parametrize(
    "items,types,times,message",
    [
        ([0], [0], [0], "nonempty"),
        ([1, 0, 2], [1, 0, 1], [1, 0, 2], "right-padded"),
        ([1, 0], [1, 1], [1, 0], "padding"),
        ([1, 2], [1, 1], [2, 1], "nondecreasing"),
        ([1] * 5, [1] * 5, [1] * 5, "max_length"),
    ],
)
def test_invalid_history(encoder, items, types, times, message):
    with pytest.raises(ValueError, match=message):
        encoder(torch.tensor([items]), torch.tensor([types]), torch.tensor([times]))


def test_baskets_share_candidate_columns_without_duplicate_weight(encoder):
    head = NextItemHead(8, 16)
    ids = torch.tensor([[1], [2], [3]])
    states = encoder.encode(ids, ids, torch.zeros_like(ids))
    loss = head.in_batch_loss(states, torch.tensor([[7, 7, 5], [5, 0, 0], [6, 0, 0]]))
    scores = head(states, torch.tensor([5, 6, 7])).log_softmax(dim=1)
    expected = -((scores[0, 0] + scores[0, 2]) / 2 + scores[1, 0] + scores[2, 1]) / 3
    assert_close(loss, expected)
    loss.backward()
    for weight in (encoder.items.weight, head.query.weight, head.candidates.weight):
        assert torch.isfinite(weight.grad).all()
        assert weight.grad.abs().sum() > 0


def test_single_targets_and_degenerate_batches():
    head = NextItemHead(8, 16)
    states = torch.randn(3, 16)
    targets = torch.tensor([3, 2, 3])
    scores = head(states, torch.tensor([2, 3]))
    expected = torch.nn.functional.cross_entropy(scores, torch.tensor([1, 0, 1]))
    assert_close(head.in_batch_loss(states, targets), expected)
    with pytest.raises(ValueError, match="distinct"):
        head.in_batch_loss(states, torch.tensor([1, 1, 1]))
    with pytest.raises(ValueError, match="positive"):
        head.in_batch_loss(states, torch.tensor([3, 0, 1]))
