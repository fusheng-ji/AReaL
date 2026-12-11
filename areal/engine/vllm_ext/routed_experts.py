# SPDX-License-Identifier: Apache-2.0

"""Return vLLM's routed experts (R3) from ``/v1/completions`` on vLLM without the field.

With ``--enable-return-routed-experts`` vLLM records each token's routed expert ids and
puts them on ``CompletionOutput.routed_experts`` (``[tokens - 1, layers, top_k]``).
Newer vLLM (e.g. 0.30) also returns them as ``choices[i].routed_experts``, a base64
``.npy`` string. vLLM 0.19.1 keeps them on the engine output only; this patch adds the
same field, in the same format, to each completion choice, so the client decodes one
format on every vLLM version. It does nothing when vLLM already has the field.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pybase64

_PATCH_MARKER = "_areal_routed_experts_patch"


def encode_routed_experts(routed_experts: np.ndarray) -> str:
    """Base64 ``.npy`` bytes: the format of vLLM's native ``routed_experts`` field."""

    with io.BytesIO() as buffer:
        np.save(buffer, np.asarray(routed_experts), allow_pickle=False)
        return pybase64.b64encode(buffer.getbuffer()).decode("ascii")


def install_completion_routed_experts_patch(
    serving_cls: Any | None = None, choice_cls: Any | None = None
) -> bool:
    """Patch ``request_output_to_completion_response`` to attach routed experts.

    Returns True when the patch is (or already was) installed, False when vLLM
    returns the field natively. The classes are parameters for tests only.
    """

    if choice_cls is None:
        from vllm.entrypoints.openai.completion.protocol import CompletionResponseChoice

        choice_cls = CompletionResponseChoice
    if "routed_experts" in getattr(choice_cls, "model_fields", {}):
        return False
    if serving_cls is None:
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

        serving_cls = OpenAIServingCompletion
    original = serving_cls.request_output_to_completion_response
    if getattr(original, _PATCH_MARKER, False):
        return True

    def request_output_to_completion_response(self, final_res_batch, *args, **kwargs):
        response = original(self, final_res_batch, *args, **kwargs)
        # One choice per CompletionOutput, in batch order (vLLM builds them that way).
        outputs = [output for res in final_res_batch for output in res.outputs]
        if len(outputs) != len(response.choices):
            raise RuntimeError(
                "routed_experts patch: completion choices do not match engine outputs "
                f"({len(response.choices)} vs {len(outputs)})"
            )
        for choice, output in zip(response.choices, outputs):
            routed = getattr(output, "routed_experts", None)
            if routed is not None:
                # OpenAIBaseModel allows extra fields; they are serialized.
                setattr(choice, "routed_experts", encode_routed_experts(routed))
        return response

    setattr(request_output_to_completion_response, _PATCH_MARKER, True)
    setattr(
        serving_cls,
        "request_output_to_completion_response",
        request_output_to_completion_response,
    )
    return True
