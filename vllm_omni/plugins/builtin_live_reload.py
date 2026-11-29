# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Built-in opt-in live-reload plugin for vLLM-Omni stage workers."""

from __future__ import annotations

import gc
import hashlib
import os
import sys
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.plugins.live_runtime import get_stage_rpcs, register_stage_rpc


class ProcessStateDriftError(RuntimeError):
    """Raised when process-wide execution invariants or parameter layouts drift."""


def _compute_env_digest() -> str:
    """Compute a SHA-256 digest of process environment entries without logging values."""
    hasher = hashlib.sha256()
    for key in sorted(os.environ):
        hasher.update(key.encode("utf-8", errors="surrogateescape"))
        hasher.update(b"=")
        hasher.update(os.environ[key].encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\0")
    return hasher.hexdigest()


@dataclass(frozen=True)
class ProcessStateGuard:
    """Immutable snapshot of PyTorch flags, import paths, and environment digest."""

    grad_enabled: bool
    deterministic_algorithms: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    cuda_matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    sys_path: tuple[str, ...]
    env_digest: str

    @classmethod
    def capture(cls) -> ProcessStateGuard:
        """Capture the current process-wide execution state."""
        return cls(
            grad_enabled=torch.is_grad_enabled(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
            sys_path=tuple(sys.path),
            env_digest=_compute_env_digest(),
        )

    def diff(self, other: ProcessStateGuard) -> list[str]:
        """Return human-readable descriptions of any drift against ``other``."""
        drifts: list[str] = []
        if self.grad_enabled != other.grad_enabled:
            drifts.append(f"torch.is_grad_enabled: {self.grad_enabled} -> {other.grad_enabled}")
        if self.deterministic_algorithms != other.deterministic_algorithms:
            drifts.append(
                f"torch.are_deterministic_algorithms_enabled: "
                f"{self.deterministic_algorithms} -> {other.deterministic_algorithms}"
            )
        if self.cudnn_deterministic != other.cudnn_deterministic:
            drifts.append(
                f"torch.backends.cudnn.deterministic: {self.cudnn_deterministic} -> {other.cudnn_deterministic}"
            )
        if self.cudnn_benchmark != other.cudnn_benchmark:
            drifts.append(f"torch.backends.cudnn.benchmark: {self.cudnn_benchmark} -> {other.cudnn_benchmark}")
        if self.cuda_matmul_allow_tf32 != other.cuda_matmul_allow_tf32:
            drifts.append(
                f"torch.backends.cuda.matmul.allow_tf32: "
                f"{self.cuda_matmul_allow_tf32} -> {other.cuda_matmul_allow_tf32}"
            )
        if self.cudnn_allow_tf32 != other.cudnn_allow_tf32:
            drifts.append(f"torch.backends.cudnn.allow_tf32: {self.cudnn_allow_tf32} -> {other.cudnn_allow_tf32}")
        if self.sys_path != other.sys_path:
            drifts.append(f"sys.path length/entries changed ({len(self.sys_path)} -> {len(other.sys_path)})")
        if self.env_digest != other.env_digest:
            drifts.append("os.environ SHA-256 digest changed")
        return drifts

    def verify(self) -> None:
        """Raise ``ProcessStateDriftError`` if current process state drifted."""
        current = self.capture()
        drifts = self.diff(current)
        if drifts:
            raise ProcessStateDriftError("Process state drift detected: " + "; ".join(drifts))


def parameter_layout(model: torch.nn.Module) -> dict[str, tuple[tuple[int, ...], str, str]]:
    """Snapshot shapes, dtypes, and devices for all parameters and buffers."""
    layout: dict[str, tuple[tuple[int, ...], str, str]] = {}
    for name, param in model.named_parameters():
        layout[f"param:{name}"] = (tuple(param.shape), str(param.dtype), str(param.device))
    for name, buf in model.named_buffers():
        layout[f"buffer:{name}"] = (tuple(buf.shape), str(buf.dtype), str(buf.device))
    return layout


@dataclass
class _ForwardSlot:
    original_instance_forward: Callable[..., Any] | None
    original_was_bound: bool
    original_layout: dict[str, tuple[tuple[int, ...], str, str]]
    guard: ProcessStateGuard
    reload_count: int = 0


_FORWARD_SLOTS: weakref.WeakKeyDictionary[Any, _ForwardSlot] = weakref.WeakKeyDictionary()


def _capture_original_forward(target: torch.nn.Module) -> tuple[Callable[..., Any] | None, bool]:
    """Capture instance-level ``forward`` without retaining a strong reference to ``target``."""
    instance_dict = vars(target)
    if "forward" not in instance_dict:
        return None, False
    existing = instance_dict["forward"]
    if isinstance(existing, types.MethodType) and existing.__self__ is target:
        return existing.__func__, True
    return existing, False


def _restore_original_forward(target: torch.nn.Module, slot: _ForwardSlot) -> None:
    """Restore ``target.forward`` to its pre-reload state."""
    if slot.original_instance_forward is None:
        vars(target).pop("forward", None)
    elif slot.original_was_bound:
        target.forward = types.MethodType(slot.original_instance_forward, target)
    else:
        target.forward = slot.original_instance_forward


def _resolve_stage_model(worker: Any) -> torch.nn.Module:
    runner = vars(worker).get("model_runner")
    if runner is not None:
        if isinstance(runner, torch.nn.Module):
            return runner
        runner_dict = vars(runner)
        for key in ("model", "pipeline"):
            candidate = runner_dict.get(key)
            if isinstance(candidate, torch.nn.Module):
                return candidate
        get_model = getattr(runner, "get_model", None)
        if callable(get_model):
            candidate = get_model()
            if isinstance(candidate, torch.nn.Module):
                return candidate
    direct = vars(worker).get("model")
    if isinstance(direct, torch.nn.Module):
        return direct
    raise RuntimeError(f"Could not resolve a torch.nn.Module from worker {type(worker).__name__}")


def _resolve_target_module(root: torch.nn.Module, module_path: str) -> torch.nn.Module:
    if not isinstance(module_path, str):
        raise TypeError(f"module_path must be a str, got {type(module_path).__name__}")
    return root.get_submodule(module_path)


def _verify_layout_unchanged(
    target: torch.nn.Module,
    expected: dict[str, tuple[tuple[int, ...], str, str]],
    module_path: str,
) -> None:
    current = parameter_layout(target)
    if current != expected:
        added = sorted(set(current) - set(expected))
        removed = sorted(set(expected) - set(current))
        changed = sorted(k for k in (set(current) & set(expected)) if current[k] != expected[k])
        details = []
        if added:
            details.append(f"added={added}")
        if removed:
            details.append(f"removed={removed}")
        if changed:
            details.append(f"changed={changed}")
        raise ProcessStateDriftError(f"Parameter layout drift on module {module_path!r}: " + ", ".join(details))


def hot_reload_forward(
    worker: Any,
    module_path: str,
    forward_fn: Callable[..., Any],
    *,
    check_state_guard: bool = True,
) -> dict[str, Any]:
    """Replace ``forward`` on a stage submodule while guarding state and layout invariants."""
    if not callable(forward_fn):
        raise TypeError("forward_fn must be callable")
    root = _resolve_stage_model(worker)
    target = _resolve_target_module(root, module_path)

    slot = _FORWARD_SLOTS.get(target)
    if slot is None:
        orig_fn, orig_bound = _capture_original_forward(target)
        slot = _ForwardSlot(
            original_instance_forward=orig_fn,
            original_was_bound=orig_bound,
            original_layout=parameter_layout(target),
            guard=ProcessStateGuard.capture(),
        )
        _FORWARD_SLOTS[target] = slot
    elif check_state_guard:
        slot.guard.verify()
        _verify_layout_unchanged(target, slot.original_layout, module_path)

    target.forward = types.MethodType(forward_fn, target)
    slot.reload_count += 1
    return {
        "status": "reloaded",
        "module_path": module_path,
        "reload_count": slot.reload_count,
        "tensor_count": len(slot.original_layout),
    }


def restore_forward(worker: Any, module_path: str = "") -> dict[str, Any]:
    """Restore the original ``forward`` method on a previously hot-reloaded submodule."""
    root = _resolve_stage_model(worker)
    target = _resolve_target_module(root, module_path)
    slot = _FORWARD_SLOTS.pop(target, None)
    if slot is None:
        return {"status": "unchanged", "module_path": module_path}
    _restore_original_forward(target, slot)
    return {"status": "restored", "module_path": module_path}


def reset_stage_state(worker: Any, *, verify_guard: bool = True) -> dict[str, Any]:
    """Restore all hot-reloaded submodules on a worker and release cached accelerator memory."""
    root = _resolve_stage_model(worker)
    restored = 0
    for module in root.modules():
        slot = _FORWARD_SLOTS.get(module)
        if slot is None:
            continue
        if verify_guard:
            slot.guard.verify()
            _verify_layout_unchanged(module, slot.original_layout, type(module).__name__)
        _FORWARD_SLOTS.pop(module, None)
        _restore_original_forward(module, slot)
        restored += 1

    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()

    return {
        "status": "reset",
        "restored_modules": restored,
    }


_BUILTIN_STAGE_RPCS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("hot_reload_forward", hot_reload_forward),
    ("restore_forward", restore_forward),
    ("reset_stage_state", reset_stage_state),
)


def register_builtin_live_reload() -> list[str]:
    """Register the built-in live-reload RPCs unless already provided by an external plugin."""
    existing = get_stage_rpcs()
    registered: list[str] = []
    for name, handler in _BUILTIN_STAGE_RPCS:
        if name not in existing:
            register_stage_rpc(name, handler)
            registered.append(name)
    return registered


__all__ = [
    "ProcessStateDriftError",
    "ProcessStateGuard",
    "hot_reload_forward",
    "parameter_layout",
    "register_builtin_live_reload",
    "reset_stage_state",
    "restore_forward",
]
