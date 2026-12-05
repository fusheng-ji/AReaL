"""Tests for passing extra arguments to the vLLM server."""

from __future__ import annotations

import json

import pytest
from omegaconf import OmegaConf

from areal.api.cli_args import vLLMConfig


def _cmd(cfg, **kwargs) -> list[str]:
    args = vLLMConfig.build_args(cfg, tp_size=4, pp_size=1, **kwargs)
    return vLLMConfig.build_cmd_from_args(args)


def _flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_default_adds_nothing():
    cfg = vLLMConfig(model="test-model")
    args = vLLMConfig.build_args(cfg, tp_size=4, pp_size=1)
    cmd = vLLMConfig.build_cmd_from_args(args)

    assert "extra_args" not in args
    assert not any(part.startswith("--extra-args") for part in cmd)
    assert cmd == _cmd(vLLMConfig(model="test-model", extra_args={}))


def test_compilation_and_cudagraph_options_are_passed():
    capture_sizes = list(range(1, 129))
    cfg = vLLMConfig(
        model="test-model",
        extra_args={
            "optimization_level": 0,
            "compilation_config": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": capture_sizes,
            },
        },
    )
    cmd = _cmd(cfg)

    assert _flag_value(cmd, "--optimization-level") == "0"
    assert json.loads(_flag_value(cmd, "--compilation-config")) == {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": capture_sizes,
    }


@pytest.mark.parametrize(
    "key",
    ["max_num_batched_tokens", "max-num-batched-tokens", "--max-num-batched-tokens"],
)
def test_keys_accept_dashes_underscores_and_leading_dashes(key):
    cmd = _cmd(vLLMConfig(model="test-model", extra_args={key: 8192}))

    assert _flag_value(cmd, "--max-num-batched-tokens") == "8192"


def test_bool_none_and_list_values():
    cfg = vLLMConfig(
        model="test-model",
        extra_args={
            "disable_log_stats": True,
            "enable_expert_parallel": False,
            "kv_transfer_config": None,
            "allowed_local_media_path": ["/data/a", "/data/b"],
        },
    )
    cmd = _cmd(cfg)

    assert "--disable-log-stats" in cmd
    assert cmd[cmd.index("--disable-log-stats") + 1].startswith("--")
    assert "--enable-expert-parallel" not in cmd
    assert "--kv-transfer-config" not in cmd
    start = cmd.index("--allowed-local-media-path")
    assert cmd[start + 1 : start + 3] == ["/data/a", "/data/b"]


@pytest.mark.parametrize(
    ("key", "kwargs"),
    [
        ("tensor-parallel-size", {}),
        ("model", {}),
        ("enforce_eager", {}),
        ("tokenizer", {}),
        ("port", {"port": 8000}),
        ("host", {"host": "0.0.0.0"}),
        ("node_rank", {"n_nodes": 2, "node_rank": 1}),
    ],
)
def test_keys_that_areal_sets_are_rejected(key, kwargs):
    cfg = vLLMConfig(model="test-model", extra_args={key: 1})

    with pytest.raises(ValueError, match="conflicts with an argument AReaL"):
        vLLMConfig.build_args(cfg, tp_size=4, pp_size=1, **kwargs)


def test_port_is_allowed_when_areal_does_not_set_it():
    cmd = _cmd(vLLMConfig(model="test-model", extra_args={"port": 9000}))

    assert _flag_value(cmd, "--port") == "9000"


@pytest.mark.parametrize("key", ["", "--", "  "])
def test_empty_keys_are_rejected(key):
    cfg = vLLMConfig(model="test-model", extra_args={key: 1})

    with pytest.raises(ValueError, match="empty key"):
        vLLMConfig.build_args(cfg, tp_size=4, pp_size=1)


def test_omegaconf_structured_config_is_supported():
    cfg = OmegaConf.structured(
        vLLMConfig(
            model="test-model",
            extra_args={"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}},
        )
    )
    args = vLLMConfig.build_args(cfg, tp_size=4, pp_size=1)

    assert "extra_args" not in args
    assert json.loads(args["compilation_config"]) == {
        "cudagraph_mode": "FULL_DECODE_ONLY"
    }


def test_build_args_does_not_mutate_the_config():
    extra = {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}
    cfg = vLLMConfig(model="test-model", extra_args=extra)

    vLLMConfig.build_args(cfg, tp_size=4, pp_size=1)
    vLLMConfig.build_args(cfg, tp_size=4, pp_size=1)

    assert cfg.extra_args == {
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}
    }
