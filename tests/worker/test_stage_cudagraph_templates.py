# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for CUDA graph template retention and recapture protocol."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.cudagraph import (
    RecapturableCudaGraphRunner,
    create_cuda_graph,
    finalize_cuda_graph,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeCudaGraph:
    def __init__(self, *, keep_graph: bool = False) -> None:
        self.keep_graph = keep_graph
        self.instantiated = 0
        self.replayed = 0
        self.registered_generators: list[object] = []

    def instantiate(self) -> None:
        self.instantiated += 1

    def replay(self) -> None:
        self.replayed += 1

    def register_generator_state(self, generator: object) -> None:
        self.registered_generators.append(generator)


class _FakeStream:
    def __init__(self, device=None) -> None:
        self.device = device

    def wait_stream(self, other) -> None:
        return None


def test_create_cuda_graph_default_and_keep_graph():
    created: list[_FakeCudaGraph] = []

    def _factory(**kwargs):
        g = _FakeCudaGraph(**kwargs)
        created.append(g)
        return g

    with patch.object(torch.cuda, "CUDAGraph", side_effect=_factory):
        g_default, needs_inst = create_cuda_graph()
        assert needs_inst is False
        assert g_default.keep_graph is False

        g_kept, needs_inst_kept = create_cuda_graph(keep_graph=True)
        assert needs_inst_kept is True
        assert g_kept.keep_graph is True

    assert len(created) == 2


@pytest.mark.parametrize("error_cls", [TypeError, RuntimeError])
def test_create_cuda_graph_falls_back_when_runtime_rejects_keep_graph(error_cls):
    calls: list[dict[str, object]] = []

    def _factory(**kwargs):
        calls.append(kwargs)
        if kwargs.get("keep_graph"):
            raise error_cls("keep_graph unsupported")
        return _FakeCudaGraph()

    with patch.object(torch.cuda, "CUDAGraph", side_effect=_factory):
        graph, needs_instantiate = create_cuda_graph(keep_graph=True)
        assert needs_instantiate is False
        assert graph.keep_graph is False

    assert calls == [{"keep_graph": True}, {}]


def test_finalize_cuda_graph_instantiates_only_when_needed():
    g_kept = _FakeCudaGraph(keep_graph=True)
    finalize_cuda_graph(g_kept, True)
    assert g_kept.instantiated == 1

    g_plain = _FakeCudaGraph(keep_graph=False)
    finalize_cuda_graph(g_plain, False)
    assert g_plain.instantiated == 0


def test_talker_cuda_narrow_step_keep_graph_and_recapture():
    from vllm_omni.worker.talker_cuda_graph import CUDANarrowStep

    step = CUDANarrowStep(
        rows=1,
        frames=2,
        inputs_embeds=SimpleNamespace(device=torch.device("cuda")),  # type: ignore[arg-type]
        positions=torch.zeros(1, dtype=torch.long),
        step_slots=torch.zeros((1, 2), dtype=torch.long),
        step_positions=torch.zeros((1, 2), dtype=torch.long),
        step_seq_lens=torch.ones((1, 2), dtype=torch.long),
        metadata={},
        keep_graph=True,
    )
    assert isinstance(step, RecapturableCudaGraphRunner)

    captured_graphs: list[_FakeCudaGraph] = []

    def _factory(**kwargs):
        g = _FakeCudaGraph(**kwargs)
        captured_graphs.append(g)
        return g

    counter = {"n": 0}

    def _forward():
        counter["n"] += 1
        return torch.tensor([counter["n"]])

    with (
        patch.object(torch.cuda, "CUDAGraph", side_effect=_factory),
        patch.object(torch.cuda, "Stream", _FakeStream),
        patch.object(torch.cuda, "current_stream", lambda device=None: _FakeStream(device)),
        patch.object(torch.cuda, "stream", lambda s: nullcontext()),
        patch.object(torch.cuda, "graph", lambda g: nullcontext()),
    ):
        step.run_model(_forward, snapshot=lambda: None, restore=lambda _: None)
        assert len(captured_graphs) == 1
        assert captured_graphs[0].keep_graph is True
        assert captured_graphs[0].instantiated == 1
        assert captured_graphs[0].replayed == 1

        step.run_fused(_forward, state_key="s0", snapshot=lambda: None, restore=lambda _: None)
        assert len(captured_graphs) == 2
        assert captured_graphs[1].keep_graph is True
        assert captured_graphs[1].instantiated == 1
        assert captured_graphs[1].replayed == 1

        # Record a failure marker and verify recapture clears graphs + failure markers.
        step.capture_failures.add(("fused", "bad"))
        step.capture_failure_reasons[("fused", "bad")] = "boom"
        cleared = step.recapture_cuda_graphs()
        assert cleared == 2
        assert len(step.graphs) == 0
        assert len(step.capture_failures) == 0
        assert len(step.capture_failure_reasons) == 0

        # Subsequent call recaptures cleanly.
        step.run_model(_forward, snapshot=lambda: None, restore=lambda _: None)
        assert len(captured_graphs) == 3
        assert captured_graphs[2].instantiated == 1


def test_encoder_cudagraph_manager_keep_graph_and_recapture():
    from vllm_omni.worker.encoder_cudagraph import SingleReplayEncoderCudaGraphManager

    capture_pools: list[object] = []

    class _StubManager(SingleReplayEncoderCudaGraphManager):
        def __init__(self, *, keep_graph: bool = False) -> None:
            self.keep_graph = keep_graph
            self.budget_graphs: dict[str, dict[int, object]] = {
                "default": {8: object(), 16: object()},
                "audio": {32: object()},
            }

        def capture(self, graph_pool=None) -> None:
            capture_pools.append(graph_pool)
            self.budget_graphs["default"] = {8: object()}

    mgr = _StubManager(keep_graph=True)
    assert isinstance(mgr, RecapturableCudaGraphRunner)

    with patch.object(torch.cuda, "CUDAGraph", side_effect=lambda **kw: _FakeCudaGraph(**kw)):
        graph, needs_inst = mgr._create_capture_graph()
        assert graph.keep_graph is True
        assert needs_inst is True
        mgr._finalize_capture_graph(graph, needs_inst)
        assert graph.instantiated == 1

    cleared = mgr.recapture_cuda_graphs(graph_pool="pool-1", recapture=True)
    assert cleared == 3
    assert capture_pools == ["pool-1"]
    assert list(mgr.budget_graphs["default"].keys()) == [8]

    cleared_no_recap = mgr.recapture_cuda_graphs(recapture=False)
    assert cleared_no_recap == 1
    assert mgr.budget_graphs == {}
    assert capture_pools == ["pool-1"]
