# SPDX-License-Identifier: Apache-2.0
"""Config classes for the GLM-5.4 "GlmLoop" architecture.

GLM-5.4 is a *looped* transformer: the 78-layer checkpoint (``layers.0`` ..
``layers.77``, plus an MTP layer at ``layers.78``) is executed as

    prelude (0..25) -> [loop block (26..53)] x loop_cycles -> coda (54..77)

i.e. 26 + 28*2 + 24 = 106 decoder-layer calls over 78 physical layers.
The loop block's weights are stored once and replayed. What changes between
passes is which KV the attention reads (see ``glm54_loop.py``), and each pass
is scaled by a learned per-token gate (``loop_region_gate_1_0/1_1``).

Neither transformers (through 5.27) nor vLLM (through v0.34 / r271) knows the
``glm_loop`` model type, and the checkpoint ships no ``auto_map``. The text
stack is the same DSA / MLA / MoE stack as ``glm_moe_dsa``, so these classes
reuse the native ``GlmMoeDsaConfig`` schema and add only the loop fields.
"""

from transformers.configuration_utils import PreTrainedConfig
from transformers.models.glm5_next.configuration_glm5_next import (
    Glm5NextVisionConfig,
)
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
    GlmMoeDsaConfig,
)


class GlmLoopTextConfig(GlmMoeDsaConfig):
    """Text backbone config for GLM-5.4.

    ``model_type`` stays ``glm_moe_dsa`` on purpose. vLLM keeps a hard-coded
    list of MLA model types in ``is_deepseek_mla``; a new name such as
    ``glm_loop_text`` would fall through to the non-MLA attention path and
    fail on ``topk_indices_buffer``. GLM-5.4's text stack *is* the GLM-5.2
    DSA/MLA/MoE stack, so reusing the identity is accurate rather than a
    workaround. The loop schedule is what `GlmLoop*` names and adds.
    """

    model_type = "glm_moe_dsa"

    def __init__(
        self,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_cycles: int = 2,
        loop_coda_layers: int = 24,
        loop_swa_window: int = 128,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # The checkpoint spells the text model_type as `glm_loop_text`; an
        # instance attribute from the JSON would shadow the class attribute and
        # push vLLM's `is_deepseek_mla` whitelist lookup to the non-MLA path.
        # Force the DSA identity after construction.
        self.model_type = type(self).model_type
        self._strip_mrope_section()
        self.loop_prelude_layers = loop_prelude_layers
        self.loop_layers = loop_layers
        self.loop_cycles = loop_cycles
        self.loop_coda_layers = loop_coda_layers
        self.loop_swa_window = loop_swa_window

        expected = self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers
        if self.num_hidden_layers != expected:
            raise ValueError(
                "GLM-5.4 layer schedule does not add up: "
                f"prelude {self.loop_prelude_layers} + loop {self.loop_layers} "
                f"+ coda {self.loop_coda_layers} = {expected}, but the checkpoint "
                f"declares num_hidden_layers={self.num_hidden_layers}."
            )
        # The checkpoint ships two gates (loop_region_gate_1_0 / _1_1), one
        # per pass. More passes would have no trained gate.
        if self.loop_cycles != 2:
            raise ValueError(
                "GLM-5.4 ships exactly two loop gates; loop_cycles must be 2, "
                f"got {self.loop_cycles}"
            )

        # Indexer bookkeeping for the loop block.
        #
        # A 'shared' layer consumes the top-k retrieval of the closest
        # preceding 'full' layer instead of running its own indexer. Two
        # boundaries must therefore be full:
        #
        #   * the first loop layer -- pass one must begin from a freshly
        #     computed index set, not the prelude's;
        #   * the first layer *after* the loop -- otherwise the coda would
        #     silently consume loop indices from the previous forward pass.
        #
        # The last loop layer may legitimately be 'shared' (GLM-5.4 has
        # indexer_types[53] == "shared"), consuming the last full layer inside
        # the block. Note this means an in-block 'shared' layer reuses the
        # indices its own group produced on the *current* pass.
        indexer_types = getattr(self, "indexer_types", None)
        if indexer_types is not None:
            # `DeepseekV2DecoderLayer` decides whether to build an indexer from
            # `index_topk_pattern` ("F" / "S" per layer), not from
            # `indexer_types`. Derive the pattern so a "shared" layer skips its
            # own indexer and consumes the preceding full layer's top-k.
            self.index_topk_pattern = [
                "F" if kind == "full" else "S" for kind in indexer_types
            ]
            first = self.loop_prelude_layers
            after = first + self.loop_layers
            if indexer_types[first] != "full":
                raise ValueError(
                    "GLM-5.4 requires the first loop layer to be a full indexer; "
                    f"got indexer_types[{first}]={indexer_types[first]!r}"
                )
            if after < len(indexer_types) and indexer_types[after] != "full":
                raise ValueError(
                    "GLM-5.4 requires the layer after the loop block to be a full "
                    f"indexer; got indexer_types[{after}]={indexer_types[after]!r}"
                )

    def _strip_mrope_section(self) -> None:
        """Drop `mrope_section` from the text RoPE parameters.

        The checkpoint's text config carries `mrope_section: [8, 12, 12]`
        inside `rope_parameters` because the *vision* tower needs 3-D RoPE.
        vLLM's `uses_mrope()` treats presence of that key as proof the whole
        model is multi-modal M-RoPE, then asserts the model implements
        `SupportsMRoPE` -- which a text decoder does not, so engine startup
        dies. The text decoder positions tokens along one axis, so the field
        is meaningless here and is removed; the vision tower keeps its copy.
        """
        rope = getattr(self, "rope_parameters", None)
        if not isinstance(rope, dict):
            return
        # `rope_parameters` may be flat ({"rope_type": ..., "mrope_section":
        # ...}) or nested per rope type; strip the key wherever it appears.
        containers = [rope]
        containers.extend(v for v in rope.values() if isinstance(v, dict))
        for container in containers:
            container.pop("mrope_section", None)
            container.pop("xdrope_section", None)

    @property
    def loop_start(self) -> int:
        return self.loop_prelude_layers

    @property
    def loop_end(self) -> int:
        return self.loop_prelude_layers + self.loop_layers


class GlmLoopVisionConfig(Glm5NextVisionConfig):
    """Vision tower for GLM-5.4 (``model_type: glm_loop_vision``).

    GLM-5.4's vision tower keeps the GLM-5.3-Next ViT shape (24 blocks,
    patch 14, 448px, spatial merge 2), so the native config is reused as-is
    and only the identity changes.
    """

    model_type = "glm_loop_vision"


class GlmLoopConfig(GlmMoeDsaConfig):
    """Composite config for ``GlmLoopForConditionalGeneration``.

    A ``PreTrainedConfig`` subclass registered as ``glm_loop`` so vLLM can
    resolve the checkpoint without ``trust_remote_code``.
    """

    model_type = "glm_loop"
    sub_configs = {
        "text_config": GlmLoopTextConfig,
        "vision_config": GlmLoopVisionConfig,
    }

    def __init__(
        self,
        text_config: dict | GlmLoopTextConfig | None = None,
        vision_config: dict | GlmLoopVisionConfig | None = None,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            vision = text_config.pop("vision_config", None)
            text_config = GlmLoopTextConfig(**text_config)
            if vision_config is None and isinstance(vision, dict):
                vision_config = GlmLoopVisionConfig(**vision)
        if isinstance(vision_config, dict):
            vision_config = GlmLoopVisionConfig(**vision_config)

        # Mirror the backbone onto the outer object: vLLM reads
        # ``config.indexer_types`` / ``config.hidden_size`` / MLA dims off the
        # top-level config for DSA backend selection.
        merged = {}
        if text_config is not None:
            merged.update(text_config.to_dict())
        for drop in (
            "model_type",
            "transformers_version",
            "_attn_implementation_autoset",
            "torch_dtype",
            "dtype",
            "vision_config",
        ):
            merged.pop(drop, None)
        merged.update(kwargs)
        super().__init__(**merged)

        self.text_config = text_config
        self.vision_config = vision_config

    @property
    def loop_start(self) -> int:
        return self.loop_prelude_layers

    @property
    def loop_end(self) -> int:
        return self.loop_prelude_layers + self.loop_layers

    def get_text_config(self, decoder: bool = True):
        # transformers calls this from `PreTrainedConfig` validators *inside*
        # `super().__init__`, i.e. before `self.text_config` exists. Fall back
        # to the composite object, which already mirrors the backbone fields.
        text_config = self.__dict__.get("text_config")
        return self if text_config is None else text_config


__all__ = [
    "GlmLoopConfig",
    "GlmLoopTextConfig",
    "GlmLoopVisionConfig",
]
