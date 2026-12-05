# SPDX-License-Identifier: Apache-2.0

"""Optional numerics backends for the Megatron training engine.

A numerics backend customizes how the Megatron engine computes, without AReaL
depending on it. Typical uses are kernel libraries or determinism layers that
must adjust the transformer config before the model is built, install or check
modules after it is built, and replace the LM-head log-probability function.

The engine calls three hooks, in this order:

1. ``configure(engine, tf_config)`` before the model is built. Returns the
   ``TransformerConfig`` to build with.
2. ``on_model_built(engine, models)`` right after the model is built.
3. ``lm_head_logprobs_fn(engine, default_fn)`` once, after ``on_model_built``.
   Returns a replacement for the chunked LM-head log-probability function, or
   ``None`` to keep ``default_fn``. A replacement must accept the same arguments
   and return the same output type as ``default_fn``.

Backends are selected with ``MegatronEngineConfig.numerics_backend``: either the
name of an entry point in the ``areal.megatron_numerics_backends`` group, or an
import path ``"package.module:attr"``. The resolved object is called with
``MegatronEngineConfig.numerics_options`` (a dict) and must return the backend.

With no backend configured, nothing is loaded or called and the engine behaves
exactly as before. A configured backend that cannot be loaded, or a hook that
returns an invalid value, raises instead of falling back to native behavior.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import entry_points
from typing import Any

from areal.utils import logging

logger = logging.getLogger("NumericsBackend")

ENTRY_POINT_GROUP = "areal.megatron_numerics_backends"

_HOOKS = ("configure", "on_model_built", "lm_head_logprobs_fn")


class MegatronNumericsBackend:
    """Base class with no-op hooks; subclasses override what they need."""

    name: str = "unnamed"

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        self.options = dict(options or {})

    def configure(self, engine: Any, tf_config: Any) -> Any:
        """Adjust the transformer config before the model is built."""

        return tf_config

    def on_model_built(self, engine: Any, models: Sequence[Any]) -> None:
        """Validate or install on the built model chunks."""

    def lm_head_logprobs_fn(
        self, engine: Any, default_fn: Callable[..., Any]
    ) -> Callable[..., Any] | None:
        """Return a replacement LM-head log-probability function, or ``None``."""

        return None


def _resolve_factory(name: str) -> Callable[..., Any]:
    if ":" in name:
        module_name, _, attr_path = name.partition(":")
        if not module_name or not attr_path:
            raise ValueError(
                f"numerics_backend import path must look like 'module:attr'; got {name!r}"
            )
        try:
            target: Any = importlib.import_module(module_name)
            for attr in attr_path.split("."):
                target = getattr(target, attr)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"cannot import numerics_backend {name!r}: {exc}") from exc
        return target

    matches = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
    if not matches:
        available = sorted(ep.name for ep in entry_points(group=ENTRY_POINT_GROUP))
        raise ValueError(
            f"numerics_backend {name!r} is not registered in entry point group "
            f"{ENTRY_POINT_GROUP!r}; available: {available or 'none'}. "
            "Use an import path 'module:attr' for unregistered backends."
        )
    if len(matches) > 1:
        sources = sorted(ep.value for ep in matches)
        raise ValueError(
            f"numerics_backend {name!r} is registered more than once: {sources}"
        )
    return matches[0].load()


def load_numerics_backend(
    name: str | None, options: Mapping[str, Any] | None = None
) -> Any | None:
    """Load the configured backend, or return ``None`` when none is configured."""

    if name is None:
        if options:
            raise ValueError("numerics_options is set but numerics_backend is not")
        return None
    factory = _resolve_factory(name)
    if not callable(factory):
        raise ValueError(f"numerics_backend {name!r} does not resolve to a callable")
    backend = factory(dict(options or {}))
    missing = [hook for hook in _HOOKS if not callable(getattr(backend, hook, None))]
    if missing:
        raise TypeError(
            f"numerics_backend {name!r} returned {type(backend).__name__}, "
            f"which does not implement: {', '.join(missing)}"
        )
    logger.info(
        "Loaded Megatron numerics backend %r (%s)",
        name,
        getattr(backend, "name", type(backend).__name__),
    )
    return backend


def configure_tf_config(backend: Any | None, engine: Any, tf_config: Any) -> Any:
    """Run the pre-build hook; returns the config to build with."""

    if backend is None:
        return tf_config
    configured = backend.configure(engine, tf_config)
    if configured is None:
        raise TypeError(
            "numerics backend configure() returned None; return the TransformerConfig"
        )
    return configured


def finalize_model(
    backend: Any | None,
    engine: Any,
    models: Sequence[Any],
    default_fn: Callable[..., Any],
) -> Callable[..., Any]:
    """Run the post-build hook and resolve the LM-head log-probability function."""

    if backend is None:
        return default_fn
    backend.on_model_built(engine, models)
    replacement = backend.lm_head_logprobs_fn(engine, default_fn)
    if replacement is None:
        return default_fn
    if not callable(replacement):
        raise TypeError(
            "numerics backend lm_head_logprobs_fn() must return a callable or None"
        )
    return replacement


__all__ = [
    "ENTRY_POINT_GROUP",
    "MegatronNumericsBackend",
    "configure_tf_config",
    "finalize_model",
    "load_numerics_backend",
]
