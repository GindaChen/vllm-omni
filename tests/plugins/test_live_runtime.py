# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for the opt-in live-runtime RPC registry and built-in live-reload plugin."""

from __future__ import annotations

import gc
import sys
import weakref

import pytest
import torch

from vllm_omni.config.environment_variable_inventory import (
    ENVIRONMENT_VARIABLE_INVENTORY,
    EnvironmentVariableCategory,
)
from vllm_omni.plugins.builtin_live_reload import (
    _FORWARD_SLOTS,
    ProcessStateDriftError,
    ProcessStateGuard,
    parameter_layout,
    register_builtin_live_reload,
)
from vllm_omni.plugins.live_runtime import (
    LIVE_RUNTIME_ENV_VAR,
    bind_stage_rpcs,
    clear_live_runtime_registry,
    get_stage_rpcs,
    is_live_runtime_enabled,
    register_stage_rpc,
    unregister_stage_rpc,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _TinyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        self.register_buffer("scale", torch.ones(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) * self.scale


class _TinyStageModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _TinyBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DummyRunner:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model


class _DummyWorker:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model_runner = _DummyRunner(model)

    def existing_method(self) -> str:
        return "original"


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_live_runtime_registry()
    yield
    clear_live_runtime_registry()


def test_env_var_default_disabled_and_classified(monkeypatch):
    monkeypatch.delenv(LIVE_RUNTIME_ENV_VAR, raising=False)
    assert is_live_runtime_enabled() is False

    entry = ENVIRONMENT_VARIABLE_INVENTORY[LIVE_RUNTIME_ENV_VAR]
    assert entry.category is EnvironmentVariableCategory.PUBLIC_OMNI

    for raw in ("1", "true", "YES", " on "):
        monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, raw)
        assert is_live_runtime_enabled() is True

    for raw in ("0", "false", "", "no"):
        monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, raw)
        assert is_live_runtime_enabled() is False


def test_registry_direct_decorator_and_validation():
    def ping(worker, value):
        return (worker, value)

    register_stage_rpc("ping", ping)

    @register_stage_rpc("pong")
    def pong(worker):
        return "pong"

    rpcs = get_stage_rpcs()
    assert set(rpcs) == {"ping", "pong"}
    rpcs.clear()
    assert set(get_stage_rpcs()) == {"ping", "pong"}

    with pytest.raises(ValueError, match="already registered"):
        register_stage_rpc("ping", ping)

    with pytest.raises(ValueError, match="public Python identifier"):
        register_stage_rpc("_private", ping)

    with pytest.raises(ValueError, match="public Python identifier"):
        register_stage_rpc("not-valid", ping)

    with pytest.raises(TypeError, match="callable"):
        register_stage_rpc("bad_handler", "not-a-callable")  # type: ignore[arg-type]

    removed = unregister_stage_rpc("ping")
    assert removed is ping
    assert unregister_stage_rpc("missing") is None
    assert set(get_stage_rpcs()) == {"pong"}


def test_bind_stage_rpcs_opt_in_idempotent_and_collision_safe(monkeypatch):
    worker = _DummyWorker(_TinyStageModel())

    @register_stage_rpc("stage_echo")
    def stage_echo(self, msg: str) -> str:
        return f"echo:{msg}"

    monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, "0")
    assert bind_stage_rpcs(worker) == []
    assert "stage_echo" not in vars(worker)

    monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, "1")
    assert bind_stage_rpcs(worker) == ["stage_echo"]
    assert worker.stage_echo("ok") == "echo:ok"  # type: ignore[attr-defined]
    # Idempotent on repeated bind.
    assert bind_stage_rpcs(worker) == []

    # Collision with existing class method must raise and never shadow.
    register_stage_rpc("existing_method", lambda self: "shadowed")
    with pytest.raises(ValueError, match="collides with existing attribute"):
        bind_stage_rpcs(worker)
    assert worker.existing_method() == "original"


def test_parameter_layout_tracks_parameters_and_buffers():
    model = _TinyStageModel()
    layout = parameter_layout(model)
    assert "param:block.linear.weight" in layout
    assert "buffer:block.scale" in layout
    assert layout["param:block.linear.weight"][0] == (4, 4)
    assert layout["buffer:block.scale"][0] == (4,)


def test_process_state_guard_detects_drift_without_leaking_env_values(monkeypatch):
    guard = ProcessStateGuard.capture()
    guard.verify()

    secret_val = "super-secret-token-value-12345"
    monkeypatch.setenv("VLLM_OMNI_TEST_DRIFT_SENTINEL", secret_val)
    with pytest.raises(ProcessStateDriftError) as exc_info:
        guard.verify()
    assert "SHA-256 digest changed" in str(exc_info.value)
    assert secret_val not in str(exc_info.value)

    monkeypatch.delenv("VLLM_OMNI_TEST_DRIFT_SENTINEL")
    guard.verify()

    monkeypatch.setattr(sys, "path", [*sys.path, "/nonexistent_guard_check"])
    with pytest.raises(ProcessStateDriftError, match="sys.path"):
        guard.verify()

    monkeypatch.undo()
    with torch.no_grad():
        with pytest.raises(ProcessStateDriftError, match="torch.is_grad_enabled"):
            guard.verify()


def test_builtin_live_reload_lifecycle_and_external_precedence(monkeypatch):
    monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, "1")

    # External plugin takes precedence over built-in RPC of the same name.
    custom_called = []
    register_stage_rpc("restore_forward", lambda self, module_path="": custom_called.append(module_path))
    registered = register_builtin_live_reload()
    assert registered == ["hot_reload_forward", "reset_stage_state"]

    # Clean slate for testing all 3 built-in RPCs end-to-end.
    clear_live_runtime_registry()
    assert register_builtin_live_reload() == ["hot_reload_forward", "restore_forward", "reset_stage_state"]

    model = _TinyStageModel()
    worker = _DummyWorker(model)
    bind_stage_rpcs(worker)

    x = torch.ones(2, 4)
    baseline = model(x).clone()

    def doubled_forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.linear(inp) * self.scale * 2.0

    result = worker.hot_reload_forward("block", doubled_forward)  # type: ignore[attr-defined]
    assert result["status"] == "reloaded"
    assert result["reload_count"] == 1
    assert torch.allclose(model(x), baseline * 2.0)

    # Parameter layout drift blocks subsequent hot reload.
    model.block.register_buffer("extra_buf", torch.zeros(2))
    with pytest.raises(ProcessStateDriftError, match="Parameter layout drift"):
        worker.hot_reload_forward("block", doubled_forward)  # type: ignore[attr-defined]
    del model.block._buffers["extra_buf"]

    # Restore returns original behavior.
    restored = worker.restore_forward("block")  # type: ignore[attr-defined]
    assert restored == {"status": "restored", "module_path": "block"}
    assert torch.allclose(model(x), baseline)
    assert worker.restore_forward("block") == {"status": "unchanged", "module_path": "block"}

    # Reset restores all patched submodules.
    worker.hot_reload_forward("block", doubled_forward)  # type: ignore[attr-defined]
    reset_res = worker.reset_stage_state()  # type: ignore[attr-defined]
    assert reset_res == {"status": "reset", "restored_modules": 1}
    assert torch.allclose(model(x), baseline)


def test_forward_slots_use_weak_references(monkeypatch):
    monkeypatch.setenv(LIVE_RUNTIME_ENV_VAR, "1")
    register_builtin_live_reload()

    model = _TinyStageModel()
    worker = _DummyWorker(model)
    bind_stage_rpcs(worker)
    worker.hot_reload_forward("block", lambda self, x: x)  # type: ignore[attr-defined]

    ref = weakref.ref(model.block)
    assert model.block in _FORWARD_SLOTS
    del worker
    del model
    gc.collect()
    assert ref() is None
