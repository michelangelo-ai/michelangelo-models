# Event transformer

Predict the next item from a sequence of interactions. `EventTransformer`
encodes the history once, independently of the candidates. `NextItemHead`
learns a separate query projection and item table for a retrieval task.
This is a small reference architecture, not a pretrained checkpoint.

## Try it on CPU

From the repository root, run `pip install '.[foundation-event-transformer]'`.
This example trains on three made-up histories. The first and third end in
the same event but have different next items.

```python
import torch
from michelangelo_models.architectures.foundation.event_transformer import (
    EventTransformer,
    NextItemHead,
)

torch.manual_seed(0)
encoder = EventTransformer(8, 3, d_model=16, num_layers=1, dropout=0)
head = NextItemHead(num_items=8, d_model=16)
optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=0.01)

items = torch.tensor([[1, 2, 0], [3, 4, 5], [3, 2, 0]])
types = torch.tensor([[1, 2, 0], [1, 1, 2], [1, 2, 0]])  # 1: view, 2: cart
times = torch.tensor([[0, 3000, 0], [0, 2000, 7000], [0, 3000, 0]])
targets = torch.tensor([6, 7, 8])

for _ in range(20):
    optimizer.zero_grad()
    loss = head.in_batch_loss(encoder.encode(items, types, times), targets)
    loss.backward()
    optimizer.step()

encoder.eval()
with torch.no_grad():
    states = encoder.encode(items, types, times)  # [3, 16]
    candidates = torch.tensor([8, 7, 6])
    scores = head(states, candidates)  # [3, 3] logits in candidate order
    print(candidates[scores.argmax(dim=1)])
```

## Preparing examples

- Pass aligned `int64` tensors of shape `[batch, time]`. IDs start at 1;
  right-pad both ID tensors with 0. Include at least one event per row.
  Keep at most `max_length` events before the prediction time.
- Times are nondecreasing milliseconds. Each event adds a learned embedding
  of the log-bucketed gap since the preceding event to the item, type and
  position embeddings. The first event has no gap.
- `encoder(...)` returns one state **including** each observed event, with
  zeroes at padding. `encode(...)` selects the last real state. Attention
  masks future positions, not simultaneous events: for an order basket,
  exclude **all** events at or after the target time from its history.
- The loss uses the batch's distinct target IDs as candidates, not the full
  catalog. Supply positive IDs only, optionally as a zero-padded basket per
  row. Repeated IDs share one column. Other items in the batch are assumed
  negative; unobserved positives can still occur.

Run the tests with `pip install pytest` and `python -m pytest tests/test_event_transformer.py`.
