"""Compare four training strategies on identical, time-split order baskets."""

import argparse
import json
import random
from itertools import groupby, islice
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import pandas as pd
import torch
from michelangelo.lib.evaluator.evaluator import create_evaluator
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from michelangelo_models.architectures.foundation.event_transformer import (
    EventTransformer,
    NextItemHead,
)

TYPES = {"clicks": 1, "carts": 2, "orders": 3}
HISTORY = 32
BATCH = 32
WIDTH = 32
K = 20


class Example(NamedTuple):
    history: list[tuple[int, int, int]]
    targets: list[int]


class Split(NamedTuple):
    train: dict[str, list[Example]]
    test: list[Example]
    catalog_size: int


def prepare(sessions: list[dict], cutoff_ms: int) -> Split:
    """For each timestamp, make targets before adding any tied events to history."""
    if len({s["session"] for s in sessions}) != len(sessions):
        raise ValueError("Expected one row per session")
    seen = {e["aid"] for s in sessions for e in s["events"] if e["ts"] < cutoff_ms}
    catalog = {aid: i for i, aid in enumerate(sorted(seen), start=1)}
    unknown = len(catalog) + 1  # input only, never ranked
    train = {name: [] for name in TYPES}
    test = []
    for session in sessions:
        history = []
        for ts, group in groupby(session["events"], key=lambda e: e["ts"]):
            if history and ts < history[-1][2]:
                raise ValueError("Session events must be chronological")
            events = list(group)
            if history:
                tasks = TYPES if ts < cutoff_ms else ("orders",)
                for task in tasks:
                    # Deduplicate before mapping so distinct unseen items count
                    # as distinct misses in the recall denominator.
                    aids = sorted({e["aid"] for e in events if e["type"] == task})
                    if aids:
                        targets = [catalog.get(aid, unknown) for aid in aids]
                        rows = train[task] if ts < cutoff_ms else test
                        rows.append(Example(history[-HISTORY:], targets))
            history.extend(
                (catalog.get(e["aid"], unknown), TYPES[e["type"]], ts) for e in events
            )
    return Split(train, test, len(catalog))


def encode(encoder, batch):
    histories = pad_sequence([torch.tensor(x.history) for x in batch], batch_first=True)
    return encoder.encode(*histories.unbind(dim=2))


def fit(encoder, heads, train, tasks, steps, seed):
    # A task's draws are independent of which other losses are enabled.
    rng = {name: random.Random(seed + TYPES[name]) for name in tasks}
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *heads.parameters()], lr=0.003
    )
    start = perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for name in tasks:
            rows = train[name]
            batch = rng[name].sample(rows, min(len(rows), BATCH))
            # A popular item can fill a batch. compare() has checked that
            # there is a second distinct target somewhere in this task.
            if len({item for x in batch for item in x.targets}) == 1:
                batch[-1] = next(row for row in rows if row.targets != batch[0].targets)
            targets = pad_sequence(
                [torch.tensor(x.targets) for x in batch], batch_first=True
            )
            losses.append(heads[name].in_batch_loss(encode(encoder, batch), targets))
        torch.stack(losses).mean().backward()
        optimizer.step()
    return perf_counter() - start


@torch.no_grad()
def rank(encoder, head, split):
    encoder.eval()
    candidates = torch.arange(1, split.catalog_size + 1)
    ranked = []
    for start in range(0, len(split.test), BATCH):
        states = encode(encoder, split.test[start : start + BATCH])
        scores = head(states, candidates)
        ranked.extend(candidates[scores.topk(K).indices].tolist())
    return ranked


def evaluate(examples, ranked, k=K):
    """Use one retrieval query per basket, not one per item or session."""
    rows = []
    for query, (example, predictions) in enumerate(zip(examples, ranked, strict=True)):
        if len(set(predictions)) != k or len(predictions) != k:
            raise ValueError("Expected k distinct predictions per basket")
        cohort = "1-5" if len(example.history) <= 5 else "6+"
        hits = [int(item in example.targets) for item in predictions]
        # Only ranks matter. Keep the top k and every missed positive below
        # them, preserving both recall's denominator and NDCG's ideal ranking.
        rows.extend((query, cohort, k - i, hit) for i, hit in enumerate(hits))
        rows.extend(
            (query, cohort, 0, 1) for _ in range(len(example.targets) - sum(hits))
        )
    frame = pd.DataFrame(rows, columns=["basket", "history", "rank_score", "positive"])
    metrics = [
        {
            "name": f"{name}@{k}",
            "metric": f"torchmetrics.retrieval.{metric}",
            "params": {"top_k": k},
            "columns": {
                "index_col": "basket",
                "prediction_col": "rank_score",
                "target_col": "positive",
            },
        }
        for name, metric in [
            ("recall", "RetrievalRecall"),
            ("ndcg", "RetrievalNormalizedDCG"),
        ]
    ]
    evaluator = create_evaluator({"metrics": metrics})
    result = {}
    for cohort, group in [("all", frame), *frame.groupby("history")]:
        scores = evaluator.evaluate(group)
        result[cohort] = {m["name"]: scores[m["name"]] for m in metrics}
        result[cohort]["baskets"] = group["basket"].nunique()
    return result


def compare(split: Split, steps: int, seed: int) -> dict:
    if steps < 1 or split.catalog_size <= K or not split.test:
        raise ValueError(
            f"Need positive steps, >{K} training items and held-out orders"
        )
    for name, rows in split.train.items():
        if len({item for row in rows for item in row.targets}) < 2:
            raise ValueError(f"Need two distinct training targets for {name}")

    results = {}
    for arm in ("orders_only", "clicks_frozen", "clicks_finetuned", "joint"):
        torch.manual_seed(seed)
        encoder = EventTransformer(
            split.catalog_size + 1,
            len(TYPES),
            max_length=HISTORY,
            d_model=WIDTH,
            num_layers=1,
            dropout=0,
        )
        heads = nn.ModuleDict(
            {name: NextItemHead(split.catalog_size, WIDTH) for name in TYPES}
        )
        elapsed = 0
        tasks = tuple(TYPES) if arm == "joint" else ("orders",)
        exposures = {name: steps * min(len(split.train[name]), BATCH) for name in tasks}
        if arm in ("clicks_frozen", "clicks_finetuned"):
            elapsed += fit(encoder, heads, split.train, ("clicks",), steps, seed)
            exposures["clicks"] = steps * min(len(split.train["clicks"]), BATCH)
        if arm == "clicks_frozen":
            encoder.requires_grad_(False).eval()
        elapsed += fit(encoder, heads, split.train, tasks, steps, seed)
        ranked = rank(encoder, heads["orders"], split)
        results[arm] = {
            "examples_processed": exposures,
            "training_seconds": round(elapsed, 4),
            "metrics": evaluate(split.test, ranked),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--cutoff-ms", type=int, required=True)
    parser.add_argument("--max-sessions", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.max_sessions < 1:
        parser.error("--max-sessions must be positive")
    torch.set_num_threads(1)
    with args.jsonl.open(encoding="utf-8") as source:
        sessions = [json.loads(line) for line in islice(source, args.max_sessions)]
    split = prepare(sessions, args.cutoff_ms)
    targets = [item for row in split.test for item in row.targets]
    order_items = {item for row in split.train["orders"] for item in row.targets}
    results = compare(split, args.steps, args.seed)
    report = {
        "sessions": len(sessions),
        "cutoff_ms": args.cutoff_ms,
        "seed": args.seed,
        "steps_per_phase": args.steps,
        "training_examples": {task: len(rows) for task, rows in split.train.items()},
        "catalog_size": split.catalog_size,
        "held_out_items": len(targets),
        "in_catalog": sum(item <= split.catalog_size for item in targets),
        "seen_as_order_target": sum(item in order_items for item in targets),
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
