# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the GLM-5.4 loop control flow (no NPU, no weights).

The real model needs 754 GB of weights, so these tests drive the *scheduling*
logic with stub layers: prelude once, the block `loop_cycles` times (the last
cycles through the replay path), coda once, and a gate applied per cycle.

    python3 -m pytest tests/ut/models/test_glm54_loop.py -q
"""

import os
import sys
import types

import pytest
import torch


def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


@pytest.fixture(scope="module")
def loop_mod():
    """Import glm54_loop with vLLM/vllm-ascend stubbed out."""
    for name, attrs in [
        ("vllm", {}),
        ("vllm.config", {"VllmConfig": object}),
        ("vllm.distributed", {"tensor_model_parallel_all_gather": lambda x, d: x}),
        ("vllm.forward_context", {"get_forward_context": lambda: None}),
        (
            "vllm.logger",
            {
                "init_logger": lambda name: types.SimpleNamespace(
                    debug_once=lambda *a, **k: None,
                    info_once=lambda *a, **k: None,
                    warning_once=lambda *a, **k: None,
                )
            },
        ),
        ("vllm.sequence", {"IntermediateTensors": object}),
        ("vllm.model_executor", {}),
        ("vllm.model_executor.models", {}),
        (
            "vllm.model_executor.models.utils",
            {
                "AutoWeightsLoader": object,
                "WeightsMapper": object,
                "extract_layer_index": lambda name: int(name.rsplit(".", 1)[-1]),
            },
        ),
        ("vllm_ascend", {}),
        ("vllm_ascend.attention", {}),
        ("vllm_ascend.attention.sfa_v1", {"AscendSFAImpl": object}),
        ("vllm_ascend.device", {}),
        ("vllm_ascend.device.device_op", {"DeviceOperator": object}),
        ("vllm_ascend.models", {}),
        ("vllm_ascend.models.deepseek_mtp", {"AscendGlmMoeDsaForCausalLM": object}),
    ]:
        if name not in sys.modules:
            _stub(name, **attrs)
    sys.modules.pop("glm54_loop", None)
    import glm54_loop

    return glm54_loop


class _StubTranspose(torch.nn.Module):
    """A 'decoder layer' that adds `bias` and counts its own calls."""

    def __init__(self, bias: float):
        super().__init__()
        self.bias = bias
        self.calls = 0

    def forward(self, positions, hidden, residual):
        self.calls += 1
        out = hidden + self.bias
        return out, (residual if residual is not None else 0.0)


class _StubModel:
    """Minimal `model` container: embed + layer list + final norm."""

    def __init__(self, layers, hidden_size=4):
        self.layers = layers
        self.hidden_size = hidden_size

    def embed_input_ids(self, input_ids):
        # deterministic, position-independent embedding
        return torch.full((input_ids.shape[0], self.hidden_size), 0.5)

    def norm(self, hidden, residual):
        return hidden, residual


class _StubLoopModel:
    """The parts of AscendGlmLoopForCausalLM.forward that don't touch weights."""

    def __init__(self, loop_mod, n_layers, start, block, cycles, coda):
        self.loop_start = start
        self.loop_end = start + block
        self.loop_cycles = cycles
        self.loop_swa_window = 4
        self.model = _StubModel([_StubTranspose(0.01 * (i + 1)) for i in range(n_layers)])
        self.gate_weights = torch.zeros(2, self.model.hidden_size)
        self.gate_bias = torch.zeros(2)
        self.replay_calls = []
        # forward() asserts every replay layer carries a dual-bank impl whose
        # window indices are released, so the stubs need that shape.
        dual = loop_mod._DualBankSFA
        self.replay_layers = []
        for _ in range(block):
            stub = types.SimpleNamespace(impl=dual.__new__(dual))
            stub.impl.window_indices = None
            self.replay_layers.append(stub)


def _run(loop_mod, m, tokens=3):
    """Drive forward() with _replay_layer replaced by a counting stub."""
    counted = []

    def fake_replay(idx, layer, positions, hidden, residual, win_idx):
        counted.append((idx, win_idx))
        slot = m.replay_layers[idx - m.loop_start]
        slot.impl.window_indices = win_idx
        try:
            return layer(positions, hidden, residual)
        finally:
            slot.impl.window_indices = None

    m._replay_layer = fake_replay
    positions = torch.arange(tokens)
    out = loop_mod.AscendGlmLoopForCausalLM.forward(
        m,
        input_ids=torch.zeros(tokens, dtype=torch.long),
        positions=positions,
    )
    return out, counted


def test_every_layer_runs_prelude_block_cycles_and_coda(loop_mod):
    """18 calls = 4 prelude + 6*2 block + 2 coda, with 6 replayed."""
    n, start, block, cycles, coda = 12, 4, 6, 2, 2
    m = _StubLoopModel(loop_mod, n, start, block, cycles, coda)
    _, replayed = _run(loop_mod, m)

    # prelude 4 + block 6 + block-replay 6 + coda 2
    assert [l.calls for l in m.model.layers[:start]] == [1] * start
    assert [l.calls for l in m.model.layers[start : start + block]] == [cycles] * block
    assert [l.calls for l in m.model.layers[start + block :]] == [1] * coda
    assert sum(l.calls for l in m.model.layers) == 4 + 6 * 2 + 2

    # Exactly one replay pass over the block, carrying window indices.
    assert [idx for idx, _ in replayed] == list(range(start, start + block))
    assert all(w is not None for _, w in replayed)


def test_single_cycle_does_not_replay(loop_mod):
    """With loop_cycles=1 there is no second pass and no window indices."""
    n, start, block, cycles, coda = 12, 4, 6, 1, 2
    m = _StubLoopModel(loop_mod, n, start, block, cycles, coda)
    _, replayed = _run(loop_mod, m)
    assert replayed == []
    assert [l.calls for l in m.model.layers[start : start + block]] == [1] * block


def test_more_than_two_cycles_is_rejected():
    """The checkpoint has exactly two gates, so 3+ passes is not representable."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("cfgmod", "glm54_config.py")
    cfgmod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(cfgmod)
    except Exception:
        pytest.skip("glm54_config needs transformers; covered by test_glm54_config")
    # 直接校验门控缓冲的行数契约：超出即报错
    from test_glm54_config import _text_dict

    with pytest.raises(ValueError, match="loop_cycles"):
        cfgmod.GlmLoopTextConfig(**_text_dict(loop_cycles=3))


def test_gate_is_applied_per_cycle(loop_mod):
    """Each cycle scales the block update by sigmoid(gate·x + b)."""
    n, start, block, cycles, coda = 12, 4, 6, 2, 2
    m = _StubLoopModel(loop_mod, n, start, block, cycles, coda)
    # Push gates to the extremes: cycle 0 fully open, cycle 1 fully closed.
    m.gate_weights[0].fill_(50.0)
    m.gate_weights[1].fill_(-50.0)
    out, _ = _run(loop_mod, m)
    assert torch.isfinite(out).all(), "gate must not produce NaN/Inf"

    # A closed gate on the last cycle collapses the block, so the output must
    # differ from the case where both gates are open.
    m2 = _StubLoopModel(loop_mod, n, start, block, cycles, coda)
    m2.gate_weights.fill_(50.0)
    out2, _ = _run(loop_mod, m2)
    assert not torch.allclose(out, out2), "gate values must influence the output"


def test_missing_input_ids_raises(loop_mod):
    m = _StubLoopModel(loop_mod, 12, 4, 6, 2, 2)
    m._replay_layer = lambda *a: None
    with pytest.raises(ValueError, match="input_ids or inputs_embeds"):
        loop_mod.AscendGlmLoopForCausalLM.forward(
            m, input_ids=None, positions=torch.arange(3)
        )


def test_forward_asserts_replay_invariants(loop_mod, monkeypatch):
    """forward() must assert the replay count and that indices are released.

    The model runs inside the engine-core subprocess, so the only in-model
    evidence is the assertion itself; make it fail loudly if the schedule ever
    drifts.
    """
    n, start, block, cycles, coda = 12, 4, 6, 2, 2
    m = _StubLoopModel(loop_mod, n, start, block, cycles, coda)
    dual = loop_mod._DualBankSFA
    m.replay_layers = []
    for _ in range(block):
        obj = types.SimpleNamespace(impl=dual.__new__(dual))
        obj.impl.window_indices = None
        m.replay_layers.append(obj)

    def fake_replay(idx, layer, positions, hidden, residual, win_idx):
        layer_obj = m.replay_layers[idx - start]
        layer_obj.impl.window_indices = win_idx
        try:
            return layer(positions, hidden, residual)
        finally:
            layer_obj.impl.window_indices = None

    m._replay_layer = fake_replay
    out = loop_mod.AscendGlmLoopForCausalLM.forward(
        m, input_ids=torch.zeros(3, dtype=torch.long), positions=torch.arange(3)
    )
    assert torch.isfinite(out).all()
