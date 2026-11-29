# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in stage live-runtime RPC registry for vLLM-Omni workers."""

from __future__ import annotations

import os
import types
import weakref
from collections.abc import Callable
from typing import Any

LIVE_RUNTIME_ENV_VAR = "VLLM_OMNI_ENABLE_LIVE_RUNTIME"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

_STAGE_RPC_REGISTRY: dict[str, Callable[..., Any]] = {}
_BOUND_STAGE_RPCS: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


def is_live_runtime_enabled() -> bool:
    """Return True when the opt-in live-runtime worker RPC surface is enabled."""
    return os.environ.get(LIVE_RUNTIME_ENV_VAR, "0").strip().lower() in _TRUTHY_VALUES


def _validate_rpc_name(name: str) -> None:
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"Stage RPC name must be a public Python identifier, got {name!r}")


def register_stage_rpc(
    name: str,
    handler: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Register a stage-scoped worker RPC by direct call or decorator."""
    _validate_rpc_name(name)

    def _register(func: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(func):
            raise TypeError(f"Stage RPC handler for {name!r} must be callable")
        if name in _STAGE_RPC_REGISTRY:
            raise ValueError(f"Stage RPC {name!r} is already registered")
        _STAGE_RPC_REGISTRY[name] = func
        return func

    if handler is not None:
        return _register(handler)
    return _register


def unregister_stage_rpc(name: str) -> Callable[..., Any] | None:
    """Remove a stage-scoped worker RPC from the registry if present."""
    return _STAGE_RPC_REGISTRY.pop(name, None)


def get_stage_rpcs() -> dict[str, Callable[..., Any]]:
    """Return a snapshot copy of all registered stage-scoped worker RPCs."""
    return dict(_STAGE_RPC_REGISTRY)


def clear_live_runtime_registry() -> None:
    """Clear all registered stage-scoped worker RPCs."""
    _STAGE_RPC_REGISTRY.clear()


def _has_existing_attribute(worker: Any, name: str) -> bool:
    if name in vars(worker):
        return True
    return any(name in cls.__dict__ for cls in type(worker).__mro__)


def bind_stage_rpcs(worker: Any) -> list[str]:
    """Bind registered stage RPCs onto a worker instance when opt-in is enabled.

    Refuses to shadow any pre-existing attribute or method on ``worker`` or its
    class hierarchy. Repeated calls on the same worker are idempotent for RPCs
    previously bound by this function.
    """
    if not is_live_runtime_enabled():
        return []

    bound_names = _BOUND_STAGE_RPCS.setdefault(worker, set())
    newly_bound: list[str] = []
    for name, handler in _STAGE_RPC_REGISTRY.items():
        if name in bound_names:
            continue
        if _has_existing_attribute(worker, name):
            raise ValueError(f"Stage RPC {name!r} collides with existing attribute on {type(worker).__name__}")
        vars(worker)[name] = types.MethodType(handler, worker)
        bound_names.add(name)
        newly_bound.append(name)
    return newly_bound


__all__ = [
    "LIVE_RUNTIME_ENV_VAR",
    "bind_stage_rpcs",
    "clear_live_runtime_registry",
    "get_stage_rpcs",
    "is_live_runtime_enabled",
    "register_stage_rpc",
    "unregister_stage_rpc",
]
