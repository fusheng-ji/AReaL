"""Tests for optional Megatron numerics backends."""

import sys
import types
from types import SimpleNamespace

import pytest

from areal.api.cli_args import MegatronEngineConfig
from areal.engine.megatron_utils import numerics_backend as nb


class _RecordingBackend(nb.MegatronNumericsBackend):
    name = "recording"

    def __init__(self, options):
        self.options = options
        self.calls = []

    def configure(self, engine, tf_config):
        self.calls.append(("configure", engine, tf_config))
        tf_config.sequence_parallel = False
        return tf_config

    def on_model_built(self, engine, models):
        self.calls.append(("on_model_built", engine, tuple(models)))

    def lm_head_logprobs_fn(self, engine, default_fn):
        self.calls.append(("lm_head_logprobs_fn", engine, default_fn))

        def replacement(*args, **kwargs):
            return ("replacement", args, kwargs)

        return replacement


@pytest.fixture
def fake_module(monkeypatch):
    module = types.ModuleType("fake_numerics_backend")
    module.Recording = _RecordingBackend
    module.Base = nb.MegatronNumericsBackend
    module.factories = SimpleNamespace(recording=_RecordingBackend)
    module.not_callable = 3
    module.Incomplete = lambda options: SimpleNamespace(configure=lambda e, c: c)
    monkeypatch.setitem(sys.modules, "fake_numerics_backend", module)
    return module


def _default_fn(*args, **kwargs):
    return ("default", args, kwargs)


def test_no_backend_loads_nothing():
    assert nb.load_numerics_backend(None) is None
    assert nb.load_numerics_backend(None, {}) is None


def test_options_without_backend_are_rejected():
    with pytest.raises(ValueError, match="numerics_options is set"):
        nb.load_numerics_backend(None, {"mode": "strict"})


def test_import_path_loads_backend_with_options(fake_module):
    backend = nb.load_numerics_backend(
        "fake_numerics_backend:Recording", {"mode": "strict"}
    )

    assert isinstance(backend, _RecordingBackend)
    assert backend.options == {"mode": "strict"}


def test_import_path_resolves_nested_attributes(fake_module):
    backend = nb.load_numerics_backend("fake_numerics_backend:factories.recording")

    assert isinstance(backend, _RecordingBackend)
    assert backend.options == {}


@pytest.mark.parametrize(
    ("name", "error", "message"),
    [
        ("fake_numerics_backend:", ValueError, "must look like"),
        (":Recording", ValueError, "must look like"),
        ("missing_numerics_module:Backend", ValueError, "cannot import"),
        ("fake_numerics_backend:Missing", ValueError, "cannot import"),
        ("fake_numerics_backend:not_callable", ValueError, "not resolve to a callable"),
        ("fake_numerics_backend:Incomplete", TypeError, "does not implement"),
    ],
)
def test_invalid_import_paths_fail_closed(fake_module, name, error, message):
    with pytest.raises(error, match=message):
        nb.load_numerics_backend(name)


def test_base_class_is_a_valid_no_op_backend(fake_module):
    backend = nb.load_numerics_backend("fake_numerics_backend:Base")
    tf_config = SimpleNamespace(sequence_parallel=True)

    assert nb.configure_tf_config(backend, object(), tf_config) is tf_config
    assert nb.finalize_model(backend, object(), [object()], _default_fn) is _default_fn


class _EntryPoint:
    def __init__(self, name, value, target):
        self.name = name
        self.value = value
        self._target = target

    def load(self):
        return self._target


def _patch_entry_points(monkeypatch, eps):
    def fake_entry_points(*, group):
        assert group == nb.ENTRY_POINT_GROUP
        return list(eps)

    monkeypatch.setattr(nb, "entry_points", fake_entry_points)


def test_entry_point_name_loads_backend(monkeypatch):
    _patch_entry_points(
        monkeypatch, [_EntryPoint("recording", "pkg:Recording", _RecordingBackend)]
    )

    backend = nb.load_numerics_backend("recording", {"preset": "v0"})

    assert isinstance(backend, _RecordingBackend)
    assert backend.options == {"preset": "v0"}


def test_unknown_entry_point_lists_available_backends(monkeypatch):
    _patch_entry_points(
        monkeypatch, [_EntryPoint("recording", "pkg:Recording", _RecordingBackend)]
    )

    with pytest.raises(ValueError, match=r"not registered.*\['recording'\]"):
        nb.load_numerics_backend("missing")


def test_duplicate_entry_points_are_rejected(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _EntryPoint("recording", "a:Recording", _RecordingBackend),
            _EntryPoint("recording", "b:Recording", _RecordingBackend),
        ],
    )

    with pytest.raises(ValueError, match="registered more than once"):
        nb.load_numerics_backend("recording")


def test_hooks_run_in_order_with_engine_and_models():
    backend = _RecordingBackend({})
    engine = object()
    tf_config = SimpleNamespace(sequence_parallel=True)
    models = [object(), object()]

    configured = nb.configure_tf_config(backend, engine, tf_config)
    fn = nb.finalize_model(backend, engine, models, _default_fn)

    assert configured is tf_config
    assert tf_config.sequence_parallel is False
    assert [call[0] for call in backend.calls] == [
        "configure",
        "on_model_built",
        "lm_head_logprobs_fn",
    ]
    assert all(call[1] is engine for call in backend.calls)
    assert backend.calls[1][2] == tuple(models)
    assert backend.calls[2][2] is _default_fn
    assert fn(1, temperature=1.0) == ("replacement", (1,), {"temperature": 1.0})


def test_without_backend_hooks_are_identity():
    tf_config = SimpleNamespace()

    assert nb.configure_tf_config(None, object(), tf_config) is tf_config
    assert nb.finalize_model(None, object(), [object()], _default_fn) is _default_fn


def test_configure_must_return_a_config():
    class Broken(nb.MegatronNumericsBackend):
        def configure(self, engine, tf_config):
            return None

    with pytest.raises(TypeError, match="returned None"):
        nb.configure_tf_config(Broken(), object(), SimpleNamespace())


def test_lm_head_replacement_must_be_callable():
    class Broken(nb.MegatronNumericsBackend):
        def lm_head_logprobs_fn(self, engine, default_fn):
            return "not callable"

    with pytest.raises(TypeError, match="callable or None"):
        nb.finalize_model(Broken(), object(), [], _default_fn)


def test_config_defaults_leave_backend_disabled():
    config = MegatronEngineConfig()

    assert config.numerics_backend is None
    assert config.numerics_options == {}


def test_config_accepts_backend_with_options():
    config = MegatronEngineConfig(
        numerics_backend="pkg.module:Backend", numerics_options={"mode": "strict"}
    )

    assert config.numerics_backend == "pkg.module:Backend"
    assert config.numerics_options == {"mode": "strict"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"numerics_backend": "  "}, "non-empty name"),
        (
            {"numerics_options": {"mode": "strict"}},
            "requires megatron.numerics_backend",
        ),
    ],
)
def test_config_rejects_inconsistent_backend_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MegatronEngineConfig(**kwargs)
