# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (``GlmLoop``) text decoder for vLLM-Ascend.

Layer schedule
--------------
The checkpoint stores 78 physical layers (``layers.0`` .. ``layers.77``) plus
an MTP layer at ``layers.78``. A single forward pass executes

    prelude    layers[0:26]          -> 26 calls
    loop block layers[26:54] x 2     -> 56 calls
    coda       layers[54:78]         -> 24 calls
                                    = 106 calls

The loop block's weights are stored once and replayed, so replay adds no
parameters.

What distinguishes the two passes
---------------------------------
Pass one is an ordinary DSA forward over the loop block: each layer attends
sparsely over the global KV cache selected by its indexer.

Pass two re-reads the same layers, but each layer now attends over *two* KV
representations and merges them through their softmax statistics:

  * the **global** cache built by pass one (sparse, top-k = ``index_topk``);
  * a **local sliding window** of ``loop_swa_window`` tokens in the pass-two
    cache (dense over the window).

A token inside the window is visible through both representations, which is
intentional: the merge is a joint softmax, not a union of disjoint sets.

Each pass's block output is scaled by a learned per-token gate
(``loop_region_gate_1_0`` / ``loop_region_gate_1_1``: ``[1, hidden]`` weight
plus ``[1]`` bias) before being folded back into the residual stream.

Index sharing
-------------
``indexer_types`` marks each layer ``full`` (runs its own lightning indexer)
or ``shared`` (consumes the closest preceding full layer's top-k). The loop
block starts on a full layer and the layer after the block is full, so pass
one never inherits prelude indices and the coda never inherits loop indices.
In-block ``shared`` layers consume indices produced during the *current*
pass, so pass two recomputes its own retrieval on top of pass one's cache.

Scope
-----
Text-only, eager execution, PP=1, unsharded attention (PCP = DCP = 1),
resident KV caches. These are the conditions under which the dual-KV merge is
correct; anything else is rejected at construction rather than silently
degraded.
"""

from collections.abc import Iterable
from copy import copy

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
)
from vllm.sequence import IntermediateTensors

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM

logger = init_logger(__name__)


def window_indices(positions: torch.Tensor, window: int) -> torch.Tensor:
    """Causal sliding-window indices for a batch of token positions.

    ``positions`` is the flat per-token position array (``[num_tokens]``);
    each request restarts at 0. Returns ``[num_tokens, 1, window]`` int32 with
    ``-1`` for slots before the request start, which the sparse-attention
    kernel treats as "not selected".
    """
    offsets = torch.arange(window, device=positions.device)
    starts = (positions - window + 1).clamp_min(0)
    indices = starts[:, None] + offsets
    indices = indices.masked_fill(indices > positions[:, None], -1)
    return indices.to(torch.int32).unsqueeze(1)


def merge_two_bank_attention(global_result, local_result):
    """Merge two attention results through their softmax statistics.

    Each input is ``(out, max, sum)`` as returned by the sparse-attention op
    with ``return_lse=True``, where ``max``/``sum`` are the running maximum and
    normaliser of the online softmax. The per-position convex weight derived
    from the two log-sum-exps makes the result equal to a single softmax over
    the union of both key sets.
    """
    global_out, global_max, global_sum = global_result
    local_out, local_max, local_sum = local_result

    global_lse = global_max.float() + global_sum.float().log()
    local_lse = local_max.float() + local_sum.float().log()
    local_weight = (local_lse - global_lse).sigmoid().nan_to_num()
    local_weight = local_weight.permute(1, 0, 2).reshape(*local_out.shape[:2], 1)
    merged = torch.lerp(global_out.float(), local_out.float(), local_weight)
    return merged.to(local_out.dtype)


class _DualBankSFA(AscendSFAImpl):
    """Attention impl reading the pass-one cache plus its own window cache.

    Reuses the weight-packed projections of the owning layer; only the KV
    source and the selected key set differ. Built lazily after ModelSlim has
    packed the checkpoint, so ``__dict__`` is copied from the prepared sibling
    impl.

    ``window_indices`` is set by the model for the current step, already sliced
    to this layer's query rows.
    """

    global_layer = None
    window_indices = None

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        attend = DeviceOperator.execute_sparse_flash_attention_process
        global_metadata = get_forward_context().attn_metadata[
            self.global_layer.layer_name
        ]
        global_result = attend(
            self,
            ql_nope,
            q_pe,
            self.global_layer.kv_cache,
            topk_indices,
            global_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            return_lse=True,
        )
        local_result = attend(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            self.window_indices[: ql_nope.shape[0]],
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            return_lse=True,
        )
        return merge_two_bank_attention(global_result, local_result)


class AscendGlmLoopForCausalLM(AscendGlmMoeDsaForCausalLM):
    """Text-only GLM-5.4 decoder with a replayed loop block."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        self._validate_loop_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._build_replay_state(vllm_config)
        self._load_gate_from_checkpoint = False

    # -- construction ----------------------------------------------------

    def _validate_loop_runtime(self, vllm_config: VllmConfig) -> None:
        config = vllm_config.model_config.hf_text_config
        if not hasattr(config, "loop_prelude_layers"):
            raise ValueError(
                "AscendGlmLoopForCausalLM expects a GLM-5.4 loop checkpoint; got "
                f"model_type={getattr(config, 'model_type', None)!r} without "
                "`loop_prelude_layers`."
            )
        parallel = vllm_config.parallel_config
        if not vllm_config.model_config.enforce_eager:
            raise ValueError(
                "GLM-5.4 loop replay requires --enforce-eager: the replay pass "
                "swaps the attention impl per layer, which cannot be captured by "
                "the graph compiler."
            )
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("GLM-5.4 loop replay requires pipeline_parallel_size=1")
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "GLM-5.4 loop replay does not support speculative decoding"
            )
        if (
            parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError(
                "GLM-5.4 loop replay requires colocated, unsharded attention "
                f"(got pcp={parallel.prefill_context_parallel_size}, "
                f"dcp={parallel.decode_context_parallel_size})"
            )
        if vllm_config.kv_transfer_config is not None:
            raise ValueError(
                "GLM-5.4 loop replay requires resident KV caches (no PD transfer)"
            )

    def _build_replay_state(self, vllm_config: VllmConfig) -> None:
        """Register one window-cache layer per loop layer, plus the gates."""
        config = vllm_config.model_config.hf_text_config
        start = config.loop_prelude_layers
        end = start + config.loop_layers

        # The fused-MoE runner resolves experts by the layer's ordinal in this
        # table, so the replayed block must appear twice; otherwise pass two
        # would select pass one's expert assignment.
        moe_calls = getattr(
            vllm_config.compilation_config, "static_all_moe_layers", None
        )
        if moe_calls:
            repeated = [
                name for name in moe_calls if start <= extract_layer_index(name) < end
            ]
            if repeated:
                insert_at = moe_calls.index(repeated[-1]) + 1
                moe_calls[insert_at:insert_at] = repeated

        # A distinct registry entry per loop layer lets the scheduler own and
        # reclaim the window bank's pages independently of the global bank.
        #
        # The registry is what `bind_kv_cache_to_layers` walks
        # (vllm/v1/worker/utils.py): for each `layer_name -> kv_cache` it calls
        # `forward_context[layer_name].bind_kv_cache(kv_cache)`. So registering
        # the copy under its own name is all that is needed to give the window
        # bank its own cache; do NOT clear `kv_cache` here, or binding has
        # nothing to install into.
        registry = vllm_config.compilation_config.static_forward_context
        self.replay_layers = []
        for idx in range(start, end):
            global_layer = self.model.layers[idx].self_attn.mla_attn.mla_attn
            local_layer = copy(global_layer)
            local_layer.layer_name = f"{global_layer.layer_name}.loop_window"
            # The impl is built lazily on first replay (after weight packing).
            local_layer.impl = None
            registry[local_layer.layer_name] = local_layer
            self.replay_layers.append(local_layer)

        dtype = vllm_config.model_config.dtype
        # The checkpoint carries exactly two loop gates (`loop_region_gate_1_0`
        # and `_1_1`), i.e. one scale per loop pass. A schedule with more
        # passes has no trained gate for the extra pass, so reject it here
        # rather than indexing off the end of this buffer at step time.
        if config.loop_cycles != 2:
            raise ValueError(
                "GLM-5.4 ships exactly two loop gates (loop_region_gate_1_0/1_1); "
                f"loop_cycles must be 2, got {config.loop_cycles}."
            )
        # Checkpoint-provided gate parameters; zeroed until loaded so a missing
        # gate degrades to a half-step rather than to garbage.
        self.gate_weights = torch.zeros(config.loop_cycles, config.hidden_size, dtype=dtype)
        self.gate_bias = torch.zeros(config.loop_cycles, dtype=dtype)

        self.loop_start = start
        self.loop_end = end
        self.loop_cycles = config.loop_cycles
        self.loop_swa_window = config.loop_swa_window

    # -- weights ---------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load backbone weights, the two loop gates and the MTP layer.

        Three things need handling beyond ``AutoWeightsLoader``'s defaults:

        * the checkpoint nests the text stack under ``model.language_model.``
          (VL serialisation) while the text model's modules live under
          ``model.``;
        * the loop gates are top-level tensors with no module counterpart, so
          they are pulled out of the stream and copied into the buffers;
        * the MTP layer (``layers.78``) belongs to the draft model, which is a
          separate module (``DeepSeekMTPModel``); leaving it in the stream
          would make the target model report missing parameters.

        The loop block is stored once, so no layer duplication is needed here:
        replaying ``layers[26:54]`` reuses the same parameters.
        """
        mtp_layer = self.config.num_hidden_layers  # layers.78 == MTP

        mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                # Vision tower and MTP are owned by other modules/wrappers.
                "model.visual.": None,
                f"model.layers.{mtp_layer}.": None,
                f"model.language_model.layers.{mtp_layer}.": None,
            }
        )

        def _extract_gates(stream):
            kept = []
            for name, tensor in stream:
                if name.startswith("loop_region_gate_1_"):
                    # loop_region_gate_1_<cycle>.{weight,bias}
                    cycle = int(name[len("loop_region_gate_1_")])
                    if name.endswith(".weight"):
                        self.gate_weights[cycle].copy_(
                            tensor.reshape(self.gate_weights[cycle].shape)
                        )
                    elif name.endswith(".bias"):
                        self.gate_bias[cycle].copy_(
                            tensor.reshape(self.gate_bias[cycle].shape)
                        )
                    else:
                        raise ValueError(f"Unexpected loop gate tensor: {name}")
                    self._load_gate_from_checkpoint = True
                    continue
                kept.append((name, tensor))
            return kept

        loader = AutoWeightsLoader(self)
        return loader.load_weights(mapper.apply(_extract_gates(weights)))

    # -- forward ---------------------------------------------------------

    def _replay_layer(self, idx, layer, positions, hidden, residual, win_idx):
        """Run one loop layer against both KV banks."""
        wrapper = layer.self_attn.mla_attn
        global_layer = wrapper.mla_attn
        local_layer = self.replay_layers[idx - self.loop_start]

        if not isinstance(local_layer.impl, _DualBankSFA):
            impl = _DualBankSFA.__new__(_DualBankSFA)
            impl.__dict__ = vars(global_layer.impl).copy()
            impl.global_layer = global_layer
            impl.layer_name = local_layer.layer_name
            local_layer.impl = impl

        local_layer.impl.window_indices = win_idx
        wrapper.mla_attn = local_layer
        try:
            return layer(positions, hidden, residual)
        finally:
            wrapper.mla_attn = global_layer
            local_layer.impl.window_indices = None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        # The model lives in the engine-core subprocess, so the parent cannot
        # introspect it. Log the schedule once per process at debug level; that
        # is the only in-model evidence that the replay engaged.
        model = self.model
        layers = model.layers
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError(
                    "Either input_ids or inputs_embeds must be provided to "
                    "AscendGlmLoopForCausalLM.forward"
                )
            hidden = model.embed_input_ids(input_ids)
        residual = None

        for idx in range(self.loop_start):
            hidden, residual = layers[idx](positions, hidden, residual)

        win_idx = (
            window_indices(positions, self.loop_swa_window)
            if self.loop_cycles > 1
            else None
        )
        logger.debug_once(
            "GLM-5.4 loop schedule: prelude=%d loop=[%d,%d) cycles=%d coda=%d "
            "window=%d replay_layers=%d",
            self.loop_start, self.loop_start, self.loop_end, self.loop_cycles,
            len(layers) - self.loop_end, self.loop_swa_window,
            len(self.replay_layers),
        )
        replay_calls = 0
        for cycle in range(self.loop_cycles):
            block_input = hidden if residual is None else hidden + residual
            for idx in range(self.loop_start, self.loop_end):
                layer = layers[idx]
                if cycle == 0:
                    hidden, residual = layer(positions, hidden, residual)
                else:
                    hidden, residual = self._replay_layer(
                        idx, layer, positions, hidden, residual, win_idx
                    )
                    replay_calls += 1
            candidate = hidden if residual is None else hidden + residual
            gate = torch.sigmoid(
                torch.nn.functional.linear(
                    candidate,
                    self.gate_weights[cycle : cycle + 1],
                    self.gate_bias[cycle : cycle + 1],
                )
            )
            # Fold this pass's update into the residual stream with a learned
            # per-token scale; the update is relative to the block's input.
            hidden = gate * (candidate - block_input)
            residual = block_input

        expected_replay = (self.loop_end - self.loop_start) * (self.loop_cycles - 1)
        assert replay_calls == expected_replay, (replay_calls, expected_replay)
        for layer in self.replay_layers:
            assert isinstance(layer.impl, _DualBankSFA), type(layer.impl)
            assert layer.impl.window_indices is None, "window indices must be cleared"

        for idx in range(self.loop_end, len(layers)):
            hidden, residual = layers[idx](positions, hidden, residual)

        if hidden.shape[0] != positions.shape[0]:
            combined = torch.cat([hidden, residual], dim=-1)
            combined = tensor_model_parallel_all_gather(combined, 0)
            combined = combined[: positions.shape[0]]
            hidden, residual = combined.split([model.hidden_size] * 2, dim=-1)
        hidden, _ = model.norm(hidden, residual)
        return hidden


__all__ = [
    "AscendGlmLoopForCausalLM",
    "merge_two_bank_attention",
    "window_indices",
]
