import math

import pytest
import torch

pytest.importorskip("michelangelo", reason="Install evaluation/otto/requirements.txt")
from . import benchmark as bench


def event(aid, ts, kind="clicks"):
    return {"aid": aid, "ts": ts, "type": kind}


def test_split_is_strict_and_groups_baskets_before_remapping_unknowns():
    events = [
        event(0, 1),
        event(1, 2, "carts"),
        event(1, 3, "orders"),
        event(2, 4),
        event(1, 4, "orders"),
        event(2, 4, "orders"),
        event(2, 4, "orders"),
        event(3, 4, "orders"),
        event(4, 5, "orders"),
    ]
    split = bench.prepare([{"session": 0, "events": events}], cutoff_ms=4)
    assert split.catalog_size == 2
    assert split.train["clicks"] == []
    assert split.train["orders"] == [bench.Example([(1, 1, 1), (2, 2, 2)], [2])]
    first, second = split.test
    assert first.history == [(1, 1, 1), (2, 2, 2), (2, 3, 3)]
    assert first.targets == [2, 3, 3]  # two distinct out-of-catalog items
    assert second.history[-1] == (3, 3, 4)


def test_rejects_nonchronological_or_duplicate_sessions():
    session = {"session": 1, "events": [event(1, 4), event(2, 3)]}
    with pytest.raises(ValueError, match="chronological"):
        bench.prepare([session], 4)
    with pytest.raises(ValueError, match="one row"):
        bench.prepare([session, session], 4)


def test_metrics_keep_missed_items_and_average_over_baskets():
    short = bench.Example([(1, 1, 0)], [1, 3, 9, 9])
    long = bench.Example([(1, 1, 0)] * 6, [2])
    scores = bench.evaluate([short, long], [[1, 2], [1, 2]], k=2)
    discount = 1 / math.log2(3)
    assert scores["1-5"]["recall@2"] == pytest.approx(1 / 4)
    assert scores["1-5"]["ndcg@2"] == pytest.approx(1 / (1 + discount))
    assert scores["6+"]["ndcg@2"] == pytest.approx(discount)
    assert scores["all"]["recall@2"] == pytest.approx((1 / 4 + 1) / 2)
    assert scores["all"]["baskets"] == 2
    assert bench.evaluate([long], [[1, 3]], k=2)["all"]["ndcg@2"] == 0


def test_four_arms_share_order_batches_and_only_frozen_keeps_pretrained_weights(
    monkeypatch,
):
    sessions = [
        {
            "session": i,
            "events": [
                event(i, 1),
                event(i, 2),
                event(i, 3, "carts"),
                event(i, 4, "orders"),
                event(i, 5, "orders"),
            ],
        }
        for i in range(40)
    ]
    split = bench.prepare(sessions, 5)
    fit = bench.fit
    phases = []
    order_batches = []

    def observe(encoder, heads, train, tasks, steps, seed):
        if "orders" in tasks:
            loss = heads["orders"].in_batch_loss

            def record(states, targets):
                order_batches.append(targets.clone())
                return loss(states, targets)

            monkeypatch.setattr(heads["orders"], "in_batch_loss", record)
        before = encoder.items.weight.detach().clone()
        seconds = fit(encoder, heads, train, tasks, steps, seed)
        after = encoder.items.weight.detach().clone()
        phases.append((before, after))
        return seconds

    monkeypatch.setattr(bench, "fit", observe)
    results = bench.compare(split, steps=1, seed=0)
    assert set(results) == {"orders_only", "clicks_frozen", "clicks_finetuned", "joint"}
    assert all(r["metrics"]["all"]["baskets"] == 40 for r in results.values())
    assert len(order_batches) == 4
    assert all(torch.equal(batch, order_batches[0]) for batch in order_batches)
    scratch, pre1, frozen, pre2, tuned, joint = phases
    assert torch.equal(pre1[1], pre2[1])
    assert torch.equal(pre1[1], frozen[0]) and torch.equal(pre2[1], tuned[0])
    assert torch.equal(*frozen)
    assert all(not torch.equal(*pair) for pair in (scratch, pre1, tuned, joint))
