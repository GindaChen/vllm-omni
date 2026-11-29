# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reusable CUDA graph template-retention helpers and recapture protocol."""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

import torch

logger = logging.getLogger(__name__)


def create_cuda_graph(keep_graph: bool = False) -> tuple[torch.cuda.CUDAGraph, bool]:
    """Create a ``torch.cuda.CUDAGraph`` with optional template retention.

    Returns ``(graph, needs_instantiate)``. When ``keep_graph=True`` is
    accepted by the PyTorch/CUDA runtime, the caller must invoke
    :func:`finalize_cuda_graph` after exiting the capture context so the
    retained graph template is instantiated before replay. If the runtime
    rejects ``keep_graph=True``, this falls back to a standard graph with
    ``needs_instantiate=False``.
    """
    if not keep_graph:
        return torch.cuda.CUDAGraph(), False
    try:
        return torch.cuda.CUDAGraph(keep_graph=True), True
    except (TypeError, RuntimeError) as exc:
        logger.debug(
            "CUDA runtime rejected CUDAGraph(keep_graph=True) (%s: %s); falling back to keep_graph=False",
            type(exc).__name__,
            exc,
        )
        return torch.cuda.CUDAGraph(), False


def finalize_cuda_graph(graph: torch.cuda.CUDAGraph, needs_instantiate: bool) -> None:
    """Instantiate a captured graph when template retention deferred instantiation."""
    if needs_instantiate:
        graph.instantiate()


@runtime_checkable
class RecapturableCudaGraphRunner(Protocol):
    """Protocol for omni stage runners that support graph template retention and recapture."""

    keep_graph: bool

    def recapture_cuda_graphs(self, *args: Any, **kwargs: Any) -> int:
        """Discard cached CUDA graphs and recapture (or arm lazy recapture).

        Returns the number of previously cached graphs discarded.
        """
        ...


__all__ = [
    "RecapturableCudaGraphRunner",
    "create_cuda_graph",
    "finalize_cuda_graph",
]
