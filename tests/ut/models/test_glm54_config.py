# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the GLM-5.4 (GlmLoop) config.

CPU-only; no NPU or checkpoint needed.

    python3 -m pytest tests/ut/models/test_glm54_config.py -q
"""

import json

import pytest

from vllm_ascend.models.glm54_config import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)

PRELUDE, LOOP, CYCLES, CODA = 26, 28, 2, 24
LAYERS = PRELUDE + LOOP + CODA
INDEXER = (
    ["full", "shared", "shared"]
    + ["full"] * 0
)
# 真实 checkpoint 的 indexer 形态：full 在 0,1,2 然后是每 4 层一次
_FULL_POSITIONS = {0, 1, 2} | set(range(6, LAYERS, 4))


def _indexer_types() -> list[str]:
    return ["full" if i in _FULL_POSITIONS else "shared" for i in range(LAYERS)]


def _text_dict(**over) -> dict:
    base = dict(
        model_type="glm_loop_text",
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=LAYERS,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_shared_experts=1,
        n_routed_experts=256,
        num_experts_per_tok=8,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        qk_head_dim=256,
        first_k_dense_replace=3,
        hidden_act="silu",
        max_position_embeddings=1048576,
        rms_norm_eps=1e-5,
        vocab_size=154880,
        tie_word_embeddings=False,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        attention_bias=False,
        attention_dropout=0.0,
        num_nextn_predict_layers=1,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * (LAYERS - 3),
        layer_types=["indexed_attention"] * LAYERS,
        indexer_types=_indexer_types(),
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 8000000,
            "partial_rotary_factor": 1.0,
            "mrope_section": [8, 12, 12],
        },
        loop_prelude_layers=PRELUDE,
        loop_layers=LOOP,
        loop_cycles=CYCLES,
        loop_coda_layers=CODA,
        loop_swa_window=128,
    )
    base.update(over)
    return base


def _vision_dict() -> dict:
    return dict(
        model_type="glm_loop_vision",
        depth=24,
        hidden_size=1024,
        image_size=448,
        patch_size=14,
        num_heads=16,
        intermediate_size=4096,
        out_hidden_size=6144,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )


# -- 基本形态 ---------------------------------------------------------------


def test_loop_boundaries_follow_the_layer_schedule():
    cfg = GlmLoopTextConfig(**_text_dict())
    assert cfg.loop_start == PRELUDE
    assert cfg.loop_end == PRELUDE + LOOP == 54
    assert cfg.loop_cycles == CYCLES


def test_text_config_identity_is_glm_moe_dsa():
    """vLLM's MLA whitelist keys off model_type; a new name falls off it."""
    cfg = GlmLoopTextConfig(**_text_dict())
    assert cfg.model_type == "glm_moe_dsa"


# -- indexer 语义 -----------------------------------------------------------


def test_shared_layers_become_skip_topk_pattern():
    """`shared` layers must map to `S`, or they build their own indexer."""
    cfg = GlmLoopTextConfig(**_text_dict())
    pattern = cfg.index_topk_pattern
    assert len(pattern) == LAYERS
    assert pattern[0] == "F"
    assert pattern[3] == "S"
    assert pattern[PRELUDE] == "F"          # loop 首层必须 full
    assert pattern[PRELUDE + LOOP] == "F"   # loop 后一层必须 full


def test_loop_block_rejects_shared_first_layer():
    types = _indexer_types()
    types[PRELUDE] = "shared"
    with pytest.raises(ValueError, match="first loop layer"):
        GlmLoopTextConfig(**_text_dict(indexer_types=types))


def test_loop_block_rejects_shared_layer_after_block():
    types = _indexer_types()
    types[PRELUDE + LOOP] = "shared"
    with pytest.raises(ValueError, match="after the loop block"):
        GlmLoopTextConfig(**_text_dict(indexer_types=types))


# -- mrope ------------------------------------------------------------------


def test_mrope_section_is_stripped_from_text_rope():
    """存在 mrope_section 会让 vLLM 误判为多模态 M-RoPE 并断言失败。"""
    cfg = GlmLoopTextConfig(**_text_dict())
    assert "mrope_section" not in cfg.rope_parameters
    # 其余 rope 参数保持不变
    assert cfg.rope_parameters["rope_theta"] == 8000000


def test_mrope_section_stripped_in_nested_rope_parameters():
    cfg = GlmLoopTextConfig(
        **_text_dict(
            rope_parameters={
                "main": {"rope_type": "default", "mrope_section": [1, 2, 3]},
                "compress": {"rope_type": "default"},
            }
        )
    )
    assert "mrope_section" not in cfg.rope_parameters["main"]


# -- 层数校验 ---------------------------------------------------------------


def test_layer_count_mismatch_is_rejected():
    """调度数对不上 num_hidden_layers 时必须报错。

    注意：transformers 的 strict dataclass 会先校验 layer_types 长度，
    所以这里同步加长 layer_types，把错误留给我们自己的算术校验。
    """
    n = LAYERS + 1
    with pytest.raises(ValueError, match="does not add up"):
        GlmLoopTextConfig(
            **_text_dict(
                num_hidden_layers=n,
                layer_types=["indexed_attention"] * n,
                indexer_types=["full"] * n,
                mlp_layer_types=["sparse"] * n,
            )
        )


def test_zero_cycles_is_rejected():
    with pytest.raises(ValueError, match="loop_cycles"):
        GlmLoopTextConfig(**_text_dict(loop_cycles=0))


# -- 复合 config ------------------------------------------------------------


def _composite(**over) -> dict:
    base = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": _text_dict(),
        "vision_config": _vision_dict(),
        "image_token_id": 154854,
        "video_token_id": 154855,
        "dtype": "bfloat16",
        "tie_word_embeddings": False,
        "vocab_size": 154880,
    }
    base.update(over)
    return base


def test_composite_mirrors_backbone_fields():
    cfg = GlmLoopConfig(**_composite())
    assert cfg.model_type == "glm_loop"
    assert cfg.num_hidden_layers == LAYERS
    assert cfg.hidden_size == 6144
    assert cfg.loop_start == PRELUDE
    assert cfg.loop_end == 54
    # 外层也必须拿到 indexer_types，DSA 后端据此选路
    assert len(cfg.indexer_types) == LAYERS


def test_composite_keeps_sub_configs_typed():
    cfg = GlmLoopConfig(**_composite())
    assert isinstance(cfg.text_config, GlmLoopTextConfig)
    assert isinstance(cfg.vision_config, GlmLoopVisionConfig)
    assert cfg.vision_config.depth == 24


def test_composite_survives_dict_round_trip():
    cfg = GlmLoopConfig(**_composite())
    again = GlmLoopConfig.from_dict(cfg.to_dict())
    assert again.num_hidden_layers == LAYERS
    assert again.loop_end == cfg.loop_end
    assert again.text_config.model_type == "glm_moe_dsa"


def test_get_text_config_is_safe_before_init_finishes():
    """transformers 在 super().__init__ 中途调用它，此时 text_config 还不存在。"""
    cfg = GlmLoopConfig.__new__(GlmLoopConfig)
    assert cfg.get_text_config() is cfg
