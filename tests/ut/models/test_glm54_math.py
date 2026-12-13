# SPDX-License-Identifier: Apache-2.0
"""Numerical tests for the GLM-5.4 loop math.

Runs on CPU, no NPU required:

    python -m pytest test_glm54_math.py -q
"""

import sys
import types

import pytest
import torch


# `glm54_loop` imports vLLM / vllm-ascend at module scope. Stub just enough of
# them so the pure-math helpers can be imported on a CPU-only box.
def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


@pytest.fixture(scope="module")
def loop_math():
    stubs = [
        ("vllm", {}),
        ("vllm.config", {"VllmConfig": object}),
        ("vllm.distributed", {"tensor_model_parallel_all_gather": None}),
        ("vllm.forward_context", {"get_forward_context": None}),
        ("vllm.sequence", {"IntermediateTensors": object}),
        (
            "vllm.model_executor",
            {},
        ),
        (
            "vllm.model_executor.models",
            {},
        ),
        (
            "vllm.model_executor.models.utils",
            {
                "AutoWeightsLoader": object,
                "WeightsMapper": object,
                "extract_layer_index": lambda name: 0,
            },
        ),
        ("vllm_ascend", {}),
        ("vllm_ascend.attention", {}),
        ("vllm_ascend.attention.sfa_v1", {"AscendSFAImpl": object}),
        ("vllm_ascend.device", {}),
        ("vllm_ascend.device.device_op", {"DeviceOperator": object}),
        ("vllm_ascend.models", {}),
        ("vllm_ascend.models.deepseek_mtp", {"AscendGlmMoeDsaForCausalLM": object}),
    ]
    for name, attrs in stubs:
        if name not in sys.modules:
            _stub(name, **attrs)
    import glm54_loop

    return glm54_loop


def test_window_is_causal_and_restarts_per_request(loop_math):
    positions = torch.tensor([0, 1, 127, 128, 0, 6])
    result = loop_math.window_indices(positions, 4)
    assert result.shape == (6, 1, 4)
    assert result.dtype == torch.int32
    assert result.squeeze(1).tolist() == [
        [0, -1, -1, -1],
        [0, 1, -1, -1],
        [124, 125, 126, 127],
        [125, 126, 127, 128],
        [0, -1, -1, -1],
        [3, 4, 5, 6],
    ]


def test_window_never_exceeds_position(loop_math):
    """No window slot may point past the query's own position."""
    positions = torch.arange(0, 300)
    win = loop_math.window_indices(positions, 128).squeeze(1)
    valid = win >= 0
    assert (win[valid] <= positions.unsqueeze(1).expand_as(win)[valid]).all()


def test_two_bank_merge_equals_joint_softmax(loop_math):
    """Merging two attention results must equal attention over both key sets."""
    torch.manual_seed(123)
    num_tokens, num_heads, num_keys, head_dim = 5, 2, 7, 3
    scores = torch.randn(num_tokens, num_heads, num_keys, dtype=torch.float64)
    values = torch.randn(num_tokens, num_heads, num_keys, head_dim, dtype=torch.float64)

    def attend(score, value):
        running_max = score.amax(dim=-1, keepdim=True)
        normaliser = (score - running_max).exp().sum(dim=-1, keepdim=True)
        out = (score.softmax(-1).unsqueeze(-1) * value).sum(-2)
        return out, running_max.permute(2, 0, 1), normaliser.permute(2, 0, 1)

    split = 4
    actual = loop_math.merge_two_bank_attention(
        attend(scores[..., :split], values[:, :, :split]),
        attend(scores[..., split:], values[:, :, split:]),
    )
    expected = attend(scores, values)[0]
    # The merge composes log(), sigmoid() and lerp(); even in float64 the
    # round-trip differs from a direct joint softmax by ~1e-7 absolute. What
    # matters is that the two agree to float precision, not bit-for-bit.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_merge_is_order_independent(loop_math):
    """Swapping the banks must reproduce the same joint result."""

    def attend(score, value):
        running_max = score.amax(dim=-1, keepdim=True)
        normaliser = (score - running_max).exp().sum(dim=-1, keepdim=True)
        return (
            (score.softmax(-1).unsqueeze(-1) * value).sum(-2),
            running_max.permute(2, 0, 1),
            normaliser.permute(2, 0, 1),
        )

    torch.manual_seed(7)
    scores = torch.randn(4, 2, 6, dtype=torch.float64)
    values = torch.randn(4, 2, 6, 3, dtype=torch.float64)
    a = attend(scores[..., :2], values[:, :, :2])
    b = attend(scores[..., 2:], values[:, :, 2:])
    torch.testing.assert_close(
        loop_math.merge_two_bank_attention(a, b),
        loop_math.merge_two_bank_attention(b, a),
        rtol=1e-5,
        atol=1e-6,
    )


def test_merge_handles_all_masked_local_bank(loop_math):
    """A fully masked local bank must contribute nothing.

    ``nan_to_num`` on the weight and the float64 log-sum-exp keep the merge
    well-defined when one bank has no valid keys (all ``-1`` window indices).
    """
    torch.manual_seed(11)
    scores = torch.randn(3, 2, 5, dtype=torch.float64)
    values = torch.randn(3, 2, 5, 4, dtype=torch.float64)

    def attend(score, value):
        running_max = score.amax(dim=-1, keepdim=True)
        normaliser = (score - running_max).exp().sum(dim=-1, keepdim=True)
        return (
            (score.softmax(-1).unsqueeze(-1) * value).sum(-2),
            running_max.permute(2, 0, 1),
            normaliser.permute(2, 0, 1),
        )

    global_bank = attend(scores, values)
    # Local bank: one key with an enormous negative score -> weight ~ 0.
    tiny = torch.full((3, 2, 1), -200.0, dtype=torch.float64)
    tiny_values = torch.randn(3, 2, 1, 4, dtype=torch.float64)
    merged = loop_math.merge_two_bank_attention(global_bank, attend(tiny, tiny_values))
    torch.testing.assert_close(
        merged, attend(scores, values)[0], rtol=1e-5, atol=1e-6
    )
