# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 MTP (multi-token prediction) draft model.

GLM-5.4 stores its MTP layer at ``layers.78`` (``num_hidden_layers`` is 78 and
``num_nextn_predict_layers`` is 1). The layer is a standard DeepSeek-style
predictor -- ``eh_proj`` / ``enorm`` / ``hnorm`` / ``shared_head`` plus a full
decoder block -- so it reuses ``DeepSeekMTP`` unchanged.

Two things differ from a plain DeepSeek checkpoint and are handled here:

1. The checkpoint nests the text stack under ``model.language_model.`` (VL
   serialisation), while the MTP module queries ``model.layers.78.*``.
2. The target model deliberately drops ``layers.78`` from its own weight
   stream (it belongs to this module), so both models must see the same
   checkpoint naming.

Speculative decoding with this draft is *not* enabled by this PR; the module
exists so the MTP weights have an owner and so a later PR can turn on
``--speculative-config`` without another loader change.
"""

from collections.abc import Iterable

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import WeightsMapper

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP

# `model.language_model.layers.N.` -> `model.layers.N.`  (text stack prefix)
# `model.visual.` is the vision tower and must not reach this module.
_CKPT_PREFIX_MAP = {
    "model.language_model.": "model.",
    "model.visual.": None,
}


class AscendGlmLoopMTP(AscendDeepSeekMTP):
    """MTP draft for GLM-5.4 (``layers.<num_hidden_layers>``)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        expected_mtp_layer = config.num_hidden_layers
        if not getattr(config, "num_nextn_predict_layers", 0):
            raise ValueError(
                "AscendGlmLoopMTP requires num_nextn_predict_layers >= 1; this "
                "checkpoint declares none."
            )
        if not hasattr(config, "loop_prelude_layers"):
            raise ValueError(
                "AscendGlmLoopMTP expects a GLM-5.4 loop checkpoint; got "
                f"model_type={getattr(config, 'model_type', None)!r}"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mtp_layer_index = expected_mtp_layer

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Map the VL checkpoint prefix, then defer to the DeepSeek loader."""
        mapper = WeightsMapper(orig_to_new_prefix=_CKPT_PREFIX_MAP)
        return super().load_weights(mapper.apply(weights))


__all__ = ["AscendGlmLoopMTP"]
