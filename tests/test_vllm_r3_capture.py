# SPDX-License-Identifier: Apache-2.0
"""R3 with vLLM rollout: route capture, transport and decode."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from areal.api.cli_args import (
    GenerationHyperparameters,
    InferenceEngineConfig,
    vLLMConfig,
)
from areal.api.io_struct import ModelRequest
from areal.engine.r3.asserts import R3Error
from areal.engine.r3.preprocess import decode_vllm_routed_experts
from areal.engine.vllm_ext.routed_experts import (
    encode_routed_experts,
    install_completion_routed_experts_patch,
)
from areal.engine.vllm_remote import VLLMBackend
from areal.infra import remote_inf_engine
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.utils.vllm_response import parse_vllm_generation_response

LAYERS, TOPK = 3, 2


def _routes(tokens: int, dtype=np.int32, start: int = 0) -> np.ndarray:
    return (np.arange(tokens * LAYERS * TOPK) + start).reshape(
        tokens, LAYERS, TOPK
    ).astype(dtype) % 64


def _vllm_response(
    tokens: list[int],
    finish_reason: str = "stop",
    *,
    routed: np.ndarray | None = None,
    prompt_tokens: int | None = None,
) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "finish_reason": finish_reason,
        "logprobs": {
            "tokens": [f"token_id:{t}" for t in tokens],
            "token_logprobs": [-0.1] * len(tokens),
        },
    }
    if routed is not None:
        choice["routed_experts"] = encode_routed_experts(routed)
    response: dict[str, Any] = {"choices": [choice]}
    if prompt_tokens is not None:
        response["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(tokens),
        }
    return response


# ------------------------------------------------------------------ decode


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
def test_decode_vllm_routed_experts_flattens_to_int32(dtype):
    routed = _routes(4, dtype)
    decoded = decode_vllm_routed_experts(
        encode_routed_experts(routed),
        prompt_tokens=3,
        completion_tokens=2,
        source="test",
    )
    assert decoded.dtype == np.int32
    np.testing.assert_array_equal(decoded, routed.reshape(4, -1).astype(np.int32))


def test_decode_vllm_routed_experts_rejects_wrong_row_count():
    with pytest.raises(R3Error, match="row count"):
        decode_vllm_routed_experts(
            encode_routed_experts(_routes(4)),
            prompt_tokens=3,
            completion_tokens=3,
            source="test",
        )


@pytest.mark.parametrize(
    "raw",
    [
        "not base64 npy",
        encode_routed_experts(np.zeros((4, 6), dtype=np.int32)),
        encode_routed_experts(np.zeros((4, 3, 2), dtype=np.float32)),
    ],
)
def test_decode_vllm_routed_experts_rejects_bad_payloads(raw):
    with pytest.raises(R3Error):
        decode_vllm_routed_experts(
            raw, prompt_tokens=3, completion_tokens=2, source="test"
        )


# ------------------------------------------------------------------ response


def test_parse_vllm_response_with_routes():
    result = parse_vllm_generation_response(
        _vllm_response([7, 8], routed=_routes(4), prompt_tokens=3)
    )
    assert result.output_tokens == [7, 8]
    np.testing.assert_array_equal(result.routed_experts, _routes(4).reshape(4, -1))


def test_parse_vllm_response_without_routes_is_unchanged():
    result = parse_vllm_generation_response(_vllm_response([7, 8], prompt_tokens=3))
    assert result.routed_experts is None
    assert result.output_tokens == [7, 8]


def test_parse_vllm_response_routes_need_usage():
    with pytest.raises(R3Error, match="usage"):
        parse_vllm_generation_response(_vllm_response([7], routed=_routes(3)))


def test_parse_vllm_abort_before_any_token_keeps_routes():
    result = parse_vllm_generation_response(
        _vllm_response([], "abort", routed=_routes(2), prompt_tokens=3)
    )
    assert result.output_tokens == [] and result.stop_reason == "abort"
    assert result.routed_experts.shape == (2, LAYERS * TOPK)


# ------------------------------------------------------------------ remote engine


def _make_engine() -> RemoteInfEngine:
    engine = RemoteInfEngine(
        InferenceEngineConfig(backend="vllm:d1", return_routed_experts=True),
        VLLMBackend(),
    )
    engine.addresses = ["mock-server"]
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    return engine


@pytest.mark.asyncio
async def test_agenerate_vllm_r3_abort_resubmit_keeps_one_route_per_token(monkeypatch):
    calls: list[dict[str, Any]] = []
    first = _routes(4)  # prompt 3 + 2 generated - 1
    second = np.concatenate([first, _routes(1, start=500)])  # prompt 5 + 1 - 1

    async def mock_get_session():
        return object()

    async def mock_request(**kwargs):
        calls.append(dict(kwargs["payload"]))
        if len(calls) == 1:
            return _vllm_response([100, 101], "abort", routed=first, prompt_tokens=3)
        return _vllm_response([200], "stop", routed=second, prompt_tokens=5)

    monkeypatch.setattr(
        remote_inf_engine.workflow_context, "get_aiohttp_session", mock_get_session
    )
    monkeypatch.setattr(remote_inf_engine, "arequest_with_retry", mock_request)

    resp = await _make_engine().agenerate(
        ModelRequest(
            input_ids=[1, 2, 3],
            gconfig=GenerationHyperparameters(max_new_tokens=5, max_tokens=16),
        )
    )

    assert calls[1]["prompt"] == [1, 2, 3, 100, 101]
    assert resp.output_tokens == [100, 101, 200]
    np.testing.assert_array_equal(resp.routed_experts, second.reshape(5, -1))


@pytest.mark.asyncio
async def test_agenerate_vllm_r3_missing_routes_raises(monkeypatch):
    async def mock_get_session():
        return object()

    async def mock_request(**kwargs):
        return _vllm_response([100], "stop", prompt_tokens=3)

    monkeypatch.setattr(
        remote_inf_engine.workflow_context, "get_aiohttp_session", mock_get_session
    )
    monkeypatch.setattr(remote_inf_engine, "arequest_with_retry", mock_request)

    with pytest.raises(RuntimeError, match="returned None"):
        await _make_engine().agenerate(
            ModelRequest(
                input_ids=[1, 2, 3],
                gconfig=GenerationHyperparameters(max_new_tokens=1, max_tokens=16),
            )
        )


# ------------------------------------------------------------------ launch flag


def test_vllm_config_renders_routed_experts_flag():
    cfg = vLLMConfig(model="m")
    assert "--enable-return-routed-experts" not in vLLMConfig.build_cmd(cfg, 1, 1)
    cfg.enable_return_routed_experts = True
    assert "--enable-return-routed-experts" in vLLMConfig.build_cmd(cfg, 1, 1)


# ------------------------------------------------------------------ server patch


class _Choice:  # stands in for vLLM 0.19.1's CompletionResponseChoice (no field)
    model_fields: dict[str, Any] = {"index": None, "text": None}


class _Serving:
    def request_output_to_completion_response(self, final_res_batch, request):
        choices = [
            SimpleNamespace(index=i)
            for i, _ in enumerate(o for r in final_res_batch for o in r.outputs)
        ]
        return SimpleNamespace(choices=choices)


def _batch(*routes):
    return [
        SimpleNamespace(outputs=[SimpleNamespace(routed_experts=r) for r in routes])
    ]


def test_server_patch_attaches_routes_in_the_native_format():
    serving = type("Serving", (_Serving,), {})
    assert install_completion_routed_experts_patch(serving, _Choice) is True
    assert (
        install_completion_routed_experts_patch(serving, _Choice) is True
    )  # idempotent
    routed = _routes(4, np.uint8)
    response = serving().request_output_to_completion_response(
        _batch(routed, None), request=None
    )
    first, second = response.choices
    np.testing.assert_array_equal(
        decode_vllm_routed_experts(
            first.routed_experts, prompt_tokens=3, completion_tokens=2, source="t"
        ),
        routed.reshape(4, -1),
    )
    assert not hasattr(second, "routed_experts")


def test_server_patch_skips_vllm_with_the_native_field():
    serving = type("Serving", (_Serving,), {})
    native = type("Choice", (), {"model_fields": {"routed_experts": None}})
    original = serving.request_output_to_completion_response
    assert install_completion_routed_experts_patch(serving, native) is False
    assert serving.request_output_to_completion_response is original


# ------------------------------------------------------------------ trainer config


def _trainer(rollout_backend: str, actor_backend: str, r3: bool = True):
    from areal.trainer.rl_trainer import PPOTrainer

    trainer = object.__new__(PPOTrainer)
    trainer.config = SimpleNamespace(
        rollout=SimpleNamespace(return_routed_experts=r3),
        sglang=SimpleNamespace(enable_return_routed_experts=False),
        vllm=SimpleNamespace(enable_return_routed_experts=False),
        actor=SimpleNamespace(
            megatron=SimpleNamespace(enable_router_replay=False), use_lora=False
        ),
        enable_offload=False,
    )
    trainer.rollout_alloc = SimpleNamespace(backend=rollout_backend)
    trainer.actor_alloc = SimpleNamespace(backend=actor_backend)
    return trainer


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_enable_r3_capture_sets_server_flag_and_replay(backend):
    trainer = _trainer(backend, "megatron")
    trainer._enable_r3_capture(backend)
    assert getattr(trainer.config, backend).enable_return_routed_experts is True
    assert trainer.config.actor.megatron.enable_router_replay is True


def test_enable_r3_capture_off_changes_nothing():
    trainer = _trainer("vllm", "megatron", r3=False)
    trainer._enable_r3_capture("vllm")
    assert trainer.config.vllm.enable_return_routed_experts is False
    assert trainer.config.actor.megatron.enable_router_replay is False
