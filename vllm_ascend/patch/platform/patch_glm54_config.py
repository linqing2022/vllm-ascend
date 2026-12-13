# SPDX-License-Identifier: Apache-2.0
"""Register the GLM-5.4 (`glm_loop`) config types with vLLM.

vLLM resolves ``model_type`` through ``_CONFIG_REGISTRY`` before falling back
to transformers or remote code. The GLM-5.4 checkpoint ships no ``auto_map``,
so the config must be registered here for ``AutoConfig`` to succeed.

Registered types:

===================  ==========================  ==========================
model_type           class                       used for
===================  ==========================  ==========================
``glm_loop``         ``GlmLoopConfig``           composite (text + vision)
``glm_loop_text``    ``GlmLoopTextConfig``       backbone
``glm_loop_vision``  ``GlmLoopVisionConfig``     ViT tower
===================  ==========================  ==========================

Kept separate from the model registration in ``vllm_ascend/models/__init__.py``
so the config is available before any model is constructed (``get_config``
runs first) and so the patch is removable on its own once transformers or vLLM
gains native ``glm_loop`` support.
"""

from vllm.transformers_utils.config import _CONFIG_REGISTRY

from vllm_ascend.models.glm54_config import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)

_CONFIG_REGISTRY["glm_loop"] = GlmLoopConfig
_CONFIG_REGISTRY["glm_loop_vision"] = GlmLoopVisionConfig
# The text backbone deliberately reports `glm_moe_dsa`: vLLM's `is_deepseek_mla`
# whitelist decides between MLA and plain attention, and `glm_loop_text` is not
# on it. Keep the alias resolvable so a checkpoint that spells the text
# model_type out explicitly still finds the loop-aware class.
_CONFIG_REGISTRY["glm_loop_text"] = GlmLoopTextConfig

__all__ = [
    "GlmLoopConfig",
    "GlmLoopTextConfig",
    "GlmLoopVisionConfig",
]
