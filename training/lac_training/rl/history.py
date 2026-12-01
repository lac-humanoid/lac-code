"""Layout of observation history as Isaac Lab stores it.

``ObservationManager`` keeps one buffer of ``T`` frames per term, oldest frame first, flattens
each buffer and concatenates the terms. The flat vector of a group is therefore *term-major*::

    [term 0: frame 0 .. frame T-1 | term 1: frame 0 .. frame T-1 | ...]

The adaptation module wants one vector per time step instead (*frame-major*).
"""

from __future__ import annotations

import torch


def deinterleave_history(flat: torch.Tensor, seq_len: int, dims: tuple[int, ...]) -> torch.Tensor:
    """Term-major flat history ``[B, T * sum(dims)]`` -> frames ``[B, T, sum(dims)]``.

    ``dims`` are the per-frame sizes of the terms, in declaration order. Frame 0 is the
    oldest, frame ``T - 1`` the current one.
    """
    B = flat.shape[0]
    out = []
    off = 0
    for d in dims:
        block = flat[:, off : off + d * seq_len]
        out.append(block.reshape(B, seq_len, d))
        off += d * seq_len
    assert off == flat.shape[-1], (
        f"deinterleave_history size mismatch: consumed {off} but flat has "
        f"{flat.shape[-1]} (seq_len={seq_len}, dims sum={sum(dims)})"
    )
    return torch.cat(out, dim=-1)
