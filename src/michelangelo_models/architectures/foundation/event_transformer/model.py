"""A causal encoder for typed interactions, with a separate retrieval head."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EventTransformer(nn.Module):
    """Encode right-padded histories. Item and event type IDs start at 1."""

    def __init__(
        self,
        num_items: int,
        num_event_types: int,
        *,
        max_length: int = 128,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(num_items, num_event_types, max_length, num_layers) < 1:
            raise ValueError("Vocabularies, max_length and num_layers must be positive")
        if d_model < 1 or num_heads < 1 or d_model % num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        self.items = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.types = nn.Embedding(num_event_types + 1, d_model, padding_idx=0)
        self.positions = nn.Embedding(max_length, d_model)
        self.gaps = nn.Embedding(33, d_model, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model,
                num_heads,
                dim_feedforward=4 * d_model,
                activation="gelu",
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, items: Tensor, types: Tensor, timestamps_ms: Tensor) -> Tensor:
        """Return [batch, time, d_model] states including the event at each step."""
        if items.ndim != 2 or not (items.shape == types.shape == timestamps_ms.shape):
            raise ValueError("Expected aligned [batch, time] tensors")
        if not (items.dtype == types.dtype == timestamps_ms.dtype == torch.long):
            raise TypeError("Item IDs, event types and milliseconds must be int64")
        length = items.size(1)
        if not 1 <= length <= self.positions.num_embeddings:
            raise ValueError("History length must be between 1 and max_length")
        pad = items == 0
        if pad[:, 0].any() or (pad[:, :-1] & ~pad[:, 1:]).any():
            raise ValueError("Histories must be nonempty and right-padded")
        if not torch.equal(pad, types == 0):
            raise ValueError("Item and event type padding must match")

        # Never use the last timestamp as a reference: it is in the future
        # for every earlier state. Bucket 0 denotes the first observed event.
        delta = timestamps_ms[:, 1:] - timestamps_ms[:, :-1]
        delta = delta.masked_fill(pad[:, 1:], 0)
        if (delta < 0).any():
            raise ValueError("Timestamps must be nondecreasing within each history")
        gaps = 1 + torch.log2(1 + delta.float() / 1000).long().clamp(max=31)
        positions = torch.arange(length, device=items.device)
        x = (
            self.items(items)
            + self.types(types)
            + self.positions(positions)
            + self.gaps(F.pad(gaps, (1, 0)))
        )
        future = positions[None, :] > positions[:, None]
        for layer in self.layers:
            x = layer(x, src_mask=future, src_key_padding_mask=pad)
        return self.norm(x).masked_fill(pad.unsqueeze(-1), 0)

    def encode(self, items: Tensor, types: Tensor, timestamps_ms: Tensor) -> Tensor:
        """Return the last observed state per history, before any task projection."""
        states = self(items, types, timestamps_ms)
        rows = torch.arange(items.size(0), device=items.device)
        return states[rows, items.count_nonzero(dim=1) - 1]


class NextItemHead(nn.Module):
    """Project history states and candidate IDs into a task-specific space."""

    def __init__(self, num_items: int, d_model: int, temperature: float = 0.1) -> None:
        super().__init__()
        if min(num_items, d_model) < 1:
            raise ValueError("num_items and d_model must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = temperature
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.candidates = nn.Embedding(num_items + 1, d_model, padding_idx=0)

    def forward(self, states: Tensor, candidate_ids: Tensor) -> Tensor:
        """Score a shared 1-D list of candidates; return [batch, candidates] logits."""
        if states.ndim != 2 or candidate_ids.ndim != 1 or (candidate_ids <= 0).any():
            raise ValueError("Expected [batch, d_model] states and positive 1-D IDs")
        queries = F.normalize(self.query(states), dim=-1)
        keys = F.normalize(self.candidates(candidate_ids), dim=-1)
        return (queries @ keys.T) / self.temperature

    def in_batch_loss(self, states: Tensor, targets: Tensor) -> Tensor:
        """Contrast each history with distinct items in the batch.

        Targets are positive IDs only: [batch] or zero-padded [batch, basket].
        Give each history equal weight, split uniformly over its distinct items.
        """
        if targets.ndim == 1:
            targets = targets[:, None]
        if targets.ndim != 2 or targets.size(0) != states.size(0):
            raise ValueError("Expected one target row per history")
        valid = targets != 0
        if not valid.any(dim=1).all():
            raise ValueError("Each history needs a positive item")
        ids, columns = targets[valid].unique(return_inverse=True)
        if ids.numel() < 2:
            raise ValueError("Contrastive training needs at least two distinct items")
        logits = self(states, ids)
        rows = valid.nonzero(as_tuple=True)[0]
        positives = torch.zeros_like(logits)
        positives.index_put_(
            (rows, columns), torch.ones_like(rows, dtype=logits.dtype), accumulate=True
        )
        positives.clamp_(max=1)
        return F.cross_entropy(logits, positives / positives.sum(dim=1, keepdim=True))
