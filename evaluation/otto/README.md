# Does click supervision help order retrieval?

Compare four ways to train the [event transformer](../../src/michelangelo_models/architectures/foundation/event_transformer/)
on the **same** order examples. This CPU experiment needs a local sample of
the [OTTO session data](https://github.com/otto-de/recsys-dataset), not a
Michelangelo cluster. It measures which items are retrieved given that an
order occurs, not whether a session will convert.

| Run | First phase | Order training |
| --- | --- | --- |
| `orders_only` | None | Train encoder and order head from scratch |
| `clicks_frozen` | Train on clicks | Freeze encoder, train a fresh order head |
| `clicks_finetuned` | Train on clicks | Update encoder and a fresh order head |
| `joint` | None | Average click, cart and order losses with separate heads |

## Smoke test

In a fresh Python 3.12 environment, from the repository root:

```bash
pip install '.[foundation-event-transformer]' -r evaluation/otto/requirements.txt
sample=$(mktemp)
curl -fsSL https://raw.githubusercontent.com/otto-de/recsys-dataset/f404284240ac654d0b924b2fabec0aea7b23f168/test/resources/train.jsonl -o "$sample"
python -m evaluation.otto.benchmark "$sample" --cutoff-ms 1659380000000 --steps 3
```

This upstream test fixture has **20 sessions, three held-out baskets and
only one of seven held-out items in the training catalog** at this cutoff.
Use it to check the pipeline, not to compare model quality. To run the unit
tests, install `pytest` and run `python -m pytest evaluation/otto`.

For a real comparison, pass your own representative sample of `train.jsonl`,
one chronological session per line. Set `--cutoff-ms` to a Unix timestamp
inside its observation window, before inspecting results. The script reads
the first `--max-sessions` rows (default 2,000) into memory and scores the
whole sample catalog. It does not randomly sample the file or implement the
official competition split. Use a separate validation window for tuning.

## What stays fixed

- Every run sees the same typed histories, including clicks and carts even
  in `orders_only`. Only the supervision and encoder updates change. All runs
  start from the same initialization for a given `--seed`. Each task has its
  own sampling stream, so even the order batches and in-batch negatives match.
- Each phase takes `--steps` optimizer updates (default 50), sampling up to 32
  examples per active task per update. The order exposure is matched, **not**
  the total compute. The JSON reports examples processed per task and CPU
  training-loop wall time, excluding optimizer setup and evaluation.
- The catalog and all training targets come from strictly before the cutoff.
  At each later order time, the input is the last 32 strictly earlier events
  in that session, including any already observed after the cutoff. Events
  with no history are skipped. Simultaneous orders form one basket.
- Rank every training-catalog item. Unseen history items share an unknown ID;
  unseen targets count as misses. Check `in_catalog` and `seen_as_order_target`
  against `held_out_items`: the order head only learns item vectors for items
  that appear in its training batches.
- Michelangelo's evaluator computes mean per-basket Recall@20 and binary
  NDCG@20 overall and by history length. It gets the top 20 in rank order
  plus one lower-ranked row for each missed positive. This preserves both
  denominators without materializing a basket-by-catalog data frame.

Repeat with several seeds and inspect cohort counts before drawing conclusions.
This tests transfer between behaviors within one dataset, not between domains.

Data: Philipp Normann, Sophie Baumeister and Timo Wilm,
[OTTO Recommender Systems Dataset](https://doi.org/10.34740/KAGGLE/DSV/4991874),
2023, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No data is
bundled here.
