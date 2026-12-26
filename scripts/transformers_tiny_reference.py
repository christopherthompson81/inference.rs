#!/usr/bin/env python3
"""Generate reference logits and traces from transformers for tiny integration tests.

Not invoked during normal test runs. Integration tests load committed JSON fixtures under
crates/inference/tests/fixtures/transformers_goldens/ and only invoke this script when
INFERENCE_UPDATE_TRANSFORMERS_GOLDENS=1 is set (requires torch, transformers, and safetensors).
"""

import json
import os
import re
import sys
import tempfile
import types

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def _load_glm4v_model(ckpt_dir: str, family: str):
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    text_cfg = dict(raw_cfg["text_config"])
    text_cfg["_attn_implementation"] = "eager"
    vis_cfg = dict(raw_cfg["vision_config"])
    vis_cfg["_attn_implementation"] = "eager"
    common = {
        "text_config": text_cfg,
        "vision_config": vis_cfg,
        "image_token_id": raw_cfg["image_token_id"],
        "video_token_id": raw_cfg["video_token_id"],
        "image_start_token_id": raw_cfg["image_start_token_id"],
        "image_end_token_id": raw_cfg["image_end_token_id"],
        "video_start_token_id": raw_cfg["video_start_token_id"],
        "video_end_token_id": raw_cfg["video_end_token_id"],
        "tie_word_embeddings": False,
    }
    if family == "glm4v":
        from transformers.models.glm4v.configuration_glm4v import Glm4vConfig
        from transformers.models.glm4v.modeling_glm4v import Glm4vForConditionalGeneration

        model = Glm4vForConditionalGeneration(Glm4vConfig(**common)).float().eval()
    elif family == "glm_ocr":
        from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrConfig
        from transformers.models.glm_ocr.modeling_glm_ocr import GlmOcrForConditionalGeneration

        model = GlmOcrForConditionalGeneration(GlmOcrConfig(**common)).float().eval()
    else:
        from transformers.models.glm4v_moe.configuration_glm4v_moe import Glm4vMoeConfig
        from transformers.models.glm4v_moe.modeling_glm4v_moe import Glm4vMoeForConditionalGeneration

        model = Glm4vMoeForConditionalGeneration(Glm4vMoeConfig(**common)).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    num_layers = text_cfg["num_hidden_layers"]
    mapped = {}
    for k, v in raw.items():
        if k.startswith("model.language_model.layers."):
            lid = int(k.split(".")[3])
            if lid >= num_layers:
                continue
            if family == "glm4v_moe" and ".mlp.experts." in k:
                continue
        mapped[k] = v.float()

    if family == "glm4v_moe":
        n_exp = text_cfg["n_routed_experts"]
        for lid in range(num_layers):
            p = f"model.language_model.layers.{lid}.mlp.experts"
            if f"{p}.0.gate_proj.weight" not in raw:
                continue
            gu = torch.stack(
                [
                    torch.cat(
                        [raw[f"{p}.{e}.gate_proj.weight"], raw[f"{p}.{e}.up_proj.weight"]],
                        dim=0,
                    )
                    for e in range(n_exp)
                ],
                dim=0,
            ).float()
            dn = torch.stack([raw[f"{p}.{e}.down_proj.weight"] for e in range(n_exp)], dim=0).float()
            mapped[f"{p}.gate_up_proj"] = gu
            mapped[f"{p}.down_proj"] = dn

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    return raw_cfg, model


def run_glm4v(payload: dict) -> dict:
    loaded = {}
    results = {}
    for case in payload["cases"]:
        cache_key = (case["ckpt_dir"], case["family"])
        if cache_key not in loaded:
            loaded[cache_key] = _load_glm4v_model(case["ckpt_dir"], case["family"])
        raw_cfg, model = loaded[cache_key]
        ids = torch.tensor([case["input_ids"]], dtype=torch.long)
        mm_type = torch.zeros_like(ids, dtype=torch.long)
        mm_type[ids == raw_cfg["image_token_id"]] = 2 if case["is_video"] else 1
        pv = torch.tensor(case["pixel_values"], dtype=torch.float32).reshape(case["pv_rows"], -1)
        grid = torch.tensor(case["grid_thw"], dtype=torch.long)
        with torch.no_grad():
            if case["is_video"]:
                out = model(
                    input_ids=ids,
                    mm_token_type_ids=mm_type,
                    pixel_values_videos=pv,
                    video_grid_thw=grid,
                    use_cache=False,
                )
            else:
                out = model(
                    input_ids=ids,
                    mm_token_type_ids=mm_type,
                    pixel_values=pv,
                    image_grid_thw=grid,
                    use_cache=False,
                )
        results[case["key"]] = out.logits[0, -1].tolist()
    return results


def _map_glm5_next_layers(raw: dict, num_layers: int, layer_prefix: str) -> dict:
    mapped = {}
    for k, v in raw.items():
        if layer_prefix == "" and k == "lm_head.weight":
            continue
        if k.startswith("model.language_model.layers."):
            rest = k[len("model.language_model.layers.") :]
            lid_str, suffix = rest.split(".", 1)
            if int(lid_str) >= num_layers:
                continue
            if suffix in (
                "self_attn.q_conv1d.weight",
                "self_attn.k_conv1d.weight",
                "self_attn.v_conv1d.weight",
            ):
                continue
            if suffix.startswith("hc_attn_"):
                suffix = "attn_hc." + suffix[len("hc_attn_") :]
            elif suffix.startswith("hc_ffn_"):
                suffix = "ffn_hc." + suffix[len("hc_ffn_") :]
            elif suffix in (
                "self_attn.f_a_proj.weight",
                "self_attn.f_b_proj.weight",
                "self_attn.dt_bias",
                "self_attn.A_log",
            ):
                suffix = "self_attn.forget_gate." + suffix[len("self_attn.") :]
            mapped[f"{layer_prefix}layers.{lid_str}.{suffix}"] = v.float()
        elif layer_prefix == "" and k.startswith("model.language_model."):
            mapped[k[len("model.language_model.") :]] = v.float()
        elif layer_prefix != "":
            mapped[k] = v.float()

    for lid in range(num_layers):
        q_key = f"model.language_model.layers.{lid}.self_attn.q_conv1d.weight"
        if q_key in raw:
            conv = torch.cat(
                [
                    raw[q_key],
                    raw[f"model.language_model.layers.{lid}.self_attn.k_conv1d.weight"],
                    raw[f"model.language_model.layers.{lid}.self_attn.v_conv1d.weight"],
                ],
                dim=0,
            ).float()
            mapped[f"{layer_prefix}layers.{lid}.self_attn.conv1d.weight"] = conv
    return mapped


def run_glm5_next(payload: dict) -> list:
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    ckpt_dir = payload["ckpt_dir"]
    prompt = payload["prompt"]
    cfg_json = json.load(open(f"{ckpt_dir}/config.json"))["text_config"]
    cfg_json["layer_types"] = [
        "indexed_attention" if t != "linear_attention" else t for t in cfg_json["layer_types"]
    ]
    cfg_json["_attn_implementation"] = "eager"
    cfg_json["pad_token_id"] = None
    cfg = Glm5NextTextConfig(**cfg_json)
    model = Glm5NextTextModel(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = _map_glm5_next_layers(raw, cfg.num_hidden_layers, "")
    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    lm_head = raw["lm_head.weight"].float()
    ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        prefill_logits = (out.last_hidden_state @ lm_head.t())[0]
        next_tok = int(prefill_logits[-1].argmax().item())
        next_out = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        decode_logits = (next_out.last_hidden_state @ lm_head.t())[0, 0]

    return [prefill_logits.tolist(), decode_logits.tolist()]


def run_glm5_next_vl(payload: dict) -> dict:
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    ckpt_dir = payload["ckpt_dir"]
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    text_cfg = dict(raw_cfg["text_config"])
    text_cfg["layer_types"] = [
        "indexed_attention" if t != "linear_attention" else t for t in text_cfg["layer_types"]
    ]
    text_cfg["_attn_implementation"] = "eager"
    text_cfg["pad_token_id"] = None
    vis_cfg = dict(raw_cfg["vision_config"])
    vis_cfg["_attn_implementation"] = "eager"
    cfg = Glm5NextConfig(
        text_config=text_cfg,
        vision_config=vis_cfg,
        image_token_id=raw_cfg["image_token_id"],
        image_start_token_id=raw_cfg["image_start_token_id"],
        image_end_token_id=raw_cfg["image_end_token_id"],
        video_start_token_id=raw_cfg["video_start_token_id"],
        video_end_token_id=raw_cfg["video_end_token_id"],
        tie_word_embeddings=False,
    )
    model = Glm5NextForConditionalGeneration(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = _map_glm5_next_layers(
        raw, cfg.text_config.num_hidden_layers, "model.language_model."
    )
    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    results = {}
    for case in payload["cases"]:
        ids = torch.tensor([case["input_ids"]], dtype=torch.long)
        pv = torch.tensor(case["pixel_values"], dtype=torch.float32).reshape(case["pv_rows"], -1)
        grid = torch.tensor(case["grid_thw"], dtype=torch.long)
        with torch.no_grad():
            if case["is_video"]:
                out = model(
                    input_ids=ids, pixel_values_videos=pv, video_grid_thw=grid, use_cache=False
                )
            else:
                out = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False)
        results[case["key"]] = out.logits[0, -1].tolist()
    return results


def _stack_minimax_experts(raw: dict, mapped: dict, num_layers: int, n_exp: int) -> None:
    for lid in range(num_layers):
        sp = f"model.layers.{lid}.block_sparse_moe.experts"
        dp = f"model.layers.{lid}.mlp.experts"
        gu = torch.stack(
            [
                torch.cat([raw[f"{sp}.{e}.w1.weight"], raw[f"{sp}.{e}.w3.weight"]], dim=0)
                for e in range(n_exp)
            ],
            dim=0,
        ).float()
        dn = torch.stack([raw[f"{sp}.{e}.w2.weight"] for e in range(n_exp)], dim=0).float()
        mapped[f"{dp}.gate_up_proj"] = gu
        mapped[f"{dp}.down_proj"] = dn


def run_minimax_01(payload: dict) -> list:
    from transformers.models.minimax.configuration_minimax import MiniMaxConfig
    from transformers.models.minimax.modeling_minimax import MiniMaxForCausalLM

    ckpt_dir = payload["ckpt_dir"]
    prompt_ids = payload["prompt_ids"]
    decode_steps = payload["decode_steps"]
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    cfg = MiniMaxConfig(
        vocab_size=raw_cfg["vocab_size"],
        hidden_size=raw_cfg["hidden_size"],
        intermediate_size=raw_cfg["intermediate_size"],
        num_hidden_layers=raw_cfg["num_hidden_layers"],
        num_attention_heads=raw_cfg["num_attention_heads"],
        num_key_value_heads=raw_cfg["num_key_value_heads"],
        head_dim=raw_cfg["head_dim"],
        hidden_act=raw_cfg["hidden_act"],
        max_position_embeddings=raw_cfg["max_position_embeddings"],
        rms_norm_eps=raw_cfg["rms_norm_eps"],
        num_local_experts=raw_cfg["num_local_experts"],
        num_experts_per_tok=raw_cfg["num_experts_per_tok"],
        tie_word_embeddings=raw_cfg["tie_word_embeddings"],
        layer_types=raw_cfg["layer_types"],
        block_size=raw_cfg["block_size"],
        full_attn_alpha_factor=raw_cfg["full_attn_alpha_factor"],
        full_attn_beta_factor=raw_cfg["full_attn_beta_factor"],
        linear_attn_alpha_factor=raw_cfg["linear_attn_alpha_factor"],
        linear_attn_beta_factor=raw_cfg["linear_attn_beta_factor"],
        mlp_alpha_factor=raw_cfg["mlp_alpha_factor"],
        mlp_beta_factor=raw_cfg["mlp_beta_factor"],
        rope_parameters={"rope_type": "default", "rope_theta": raw_cfg["rope_theta"]},
        _attn_implementation="eager",
    )
    model = MiniMaxForCausalLM(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = {}
    for k, v in raw.items():
        if ".block_sparse_moe.experts." in k:
            continue
        mapped[k.replace(".block_sparse_moe.", ".mlp.")] = v.float()
    _stack_minimax_experts(raw, mapped, raw_cfg["num_hidden_layers"], raw_cfg["num_local_experts"])

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    allowed_buffers = ("slope_rate", "query_decay", "key_decay", "diagonal_decay")
    missing_weights = [k for k in missing if not k.endswith(allowed_buffers)]
    assert not missing_weights and not unexpected, (missing_weights, unexpected)

    ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        prompt_logits = out.logits[0, -1].tolist()
        past = out.past_key_values
        decode_trace = []
        logits = out.logits[0, -1]
        for step in range(decode_steps):
            logprobs = F.log_softmax(logits.float(), dim=-1)
            tok = int(torch.argmax(logprobs).item())
            decode_trace.append([tok, float(logprobs[tok].item())])
            if len(decode_trace) == decode_steps:
                break
            nxt = torch.tensor([[tok]], dtype=torch.long)
            pos = torch.tensor([[len(prompt_ids) + step]], dtype=torch.long)
            out = model(input_ids=nxt, position_ids=pos, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]

    return [prompt_logits, decode_trace]


def run_minimax_m2(payload: dict) -> list:
    from transformers.models.minimax_m2.configuration_minimax_m2 import MiniMaxM2Config
    from transformers.models.minimax_m2.modeling_minimax_m2 import MiniMaxM2ForCausalLM

    ckpt_dir = payload["ckpt_dir"]
    prompt_ids = payload["prompt_ids"]
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    cfg = MiniMaxM2Config(
        vocab_size=raw_cfg["vocab_size"],
        hidden_size=raw_cfg["hidden_size"],
        intermediate_size=raw_cfg["intermediate_size"],
        num_hidden_layers=raw_cfg["num_hidden_layers"],
        num_attention_heads=raw_cfg["num_attention_heads"],
        num_key_value_heads=raw_cfg["num_key_value_heads"],
        head_dim=raw_cfg["head_dim"],
        hidden_act=raw_cfg["hidden_act"],
        max_position_embeddings=raw_cfg["max_position_embeddings"],
        rms_norm_eps=raw_cfg["rms_norm_eps"],
        num_local_experts=raw_cfg["num_local_experts"],
        num_experts_per_tok=raw_cfg["num_experts_per_tok"],
        tie_word_embeddings=raw_cfg["tie_word_embeddings"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": raw_cfg["rope_theta"],
            "partial_rotary_factor": raw_cfg["rotary_dim"] / raw_cfg["head_dim"],
        },
        _attn_implementation="eager",
    )
    model = MiniMaxM2ForCausalLM(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = {}
    for k, v in raw.items():
        if ".block_sparse_moe.experts." in k:
            continue
        mapped[k.replace(".block_sparse_moe.", ".mlp.")] = v.float()
    _stack_minimax_experts(raw, mapped, raw_cfg["num_hidden_layers"], raw_cfg["num_local_experts"])

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    return out.logits[0, -1].tolist()


def _minimax_m3_text_cfg(tc: dict) -> dict:
    return {
        "vocab_size": tc["vocab_size"],
        "hidden_size": tc["hidden_size"],
        "intermediate_size": tc["intermediate_size"],
        "dense_intermediate_size": tc["dense_intermediate_size"],
        "shared_intermediate_size": tc["shared_intermediate_size"],
        "num_hidden_layers": tc["num_hidden_layers"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "num_local_experts": tc["num_local_experts"],
        "num_experts_per_tok": tc["num_experts_per_tok"],
        "routed_scaling_factor": tc["routed_scaling_factor"],
        "rotary_dim": tc["rotary_dim"],
        "swiglu_alpha": tc["swiglu_alpha"],
        "swiglu_limit": tc["swiglu_limit"],
        "tie_word_embeddings": tc["tie_word_embeddings"],
        "moe_layer_freq": tc["moe_layer_freq"],
        "sparse_attention_config": tc["sparse_attention_config"],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": tc["rope_theta"],
            "partial_rotary_factor": tc["rotary_dim"] / tc["head_dim"],
        },
        "_attn_implementation": "eager",
    }


def _map_minimax_m3_text_weights(raw: dict, tc: dict, dst_prefix: str) -> dict:
    mapped = {}
    for k, v in raw.items():
        if dst_prefix and not k.startswith("language_model."):
            continue
        sk = k.removeprefix("language_model.")
        if ".block_sparse_moe.experts." in sk:
            continue
        if ".mlp.gate_proj.weight" in sk or ".mlp.up_proj.weight" in sk:
            continue
        if (
            ".block_sparse_moe.shared_experts.gate_proj.weight" in sk
            or ".block_sparse_moe.shared_experts.up_proj.weight" in sk
        ):
            continue
        if dst_prefix and sk == "lm_head.weight":
            mapped["lm_head.weight"] = v.float()
            continue
        if ".self_attn.index_" in sk:
            sk = sk.replace(".self_attn.index_", ".self_attn.indexer.")
        elif ".block_sparse_moe.gate.weight" in sk:
            sk = sk.replace(".block_sparse_moe.gate.weight", ".mlp.gate.weight")
        elif ".block_sparse_moe.e_score_correction_bias" in sk:
            sk = sk.replace(
                ".block_sparse_moe.e_score_correction_bias",
                ".mlp.gate.e_score_correction_bias",
            )
        elif ".block_sparse_moe.shared_experts.down_proj.weight" in sk:
            sk = sk.replace(".block_sparse_moe.shared_experts.", ".mlp.shared_experts.")
        if dst_prefix:
            mapped[dst_prefix + sk.removeprefix("model.")] = v.float()
        else:
            mapped[sk] = v.float()

    n_exp = tc["num_local_experts"]
    moe_freq = tc["moe_layer_freq"]
    for lid in range(tc["num_hidden_layers"]):
        p = f"language_model.model.layers.{lid}"
        dp = f"{dst_prefix}layers.{lid}" if dst_prefix else f"model.layers.{lid}"
        if moe_freq[lid] == 0:
            mapped[f"{dp}.mlp.gate_up_proj.weight"] = torch.cat(
                [raw[f"{p}.mlp.gate_proj.weight"], raw[f"{p}.mlp.up_proj.weight"]],
                dim=0,
            ).float()
        else:
            sp = f"{p}.block_sparse_moe.experts"
            mapped[f"{dp}.mlp.experts.gate_up_proj"] = torch.stack(
                [
                    torch.cat([raw[f"{sp}.{e}.w1.weight"], raw[f"{sp}.{e}.w3.weight"]], dim=0)
                    for e in range(n_exp)
                ],
                dim=0,
            ).float()
            mapped[f"{dp}.mlp.experts.down_proj"] = torch.stack(
                [raw[f"{sp}.{e}.w2.weight"] for e in range(n_exp)], dim=0
            ).float()
            shp = f"{p}.block_sparse_moe.shared_experts"
            mapped[f"{dp}.mlp.shared_experts.gate_up_proj.weight"] = torch.cat(
                [raw[f"{shp}.gate_proj.weight"], raw[f"{shp}.up_proj.weight"]],
                dim=0,
            ).float()
    return mapped


def run_minimax_m3(payload: dict) -> list:
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLTextConfig
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLForCausalLM

    ckpt_dir = payload["ckpt_dir"]
    prompt_ids = payload["prompt_ids"]
    decode_steps = payload["decode_steps"]
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    cfg = MiniMaxM3VLTextConfig(**_minimax_m3_text_cfg(raw_cfg))
    model = MiniMaxM3VLForCausalLM(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = _map_minimax_m3_text_weights(raw, raw_cfg, "")
    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        logits = out.logits[0, -1].float()
        prefill_logits = logits.tolist()
        past = out.past_key_values
        trace = []
        cur_logits = logits
        for step in range(decode_steps):
            lp = torch.log_softmax(cur_logits, dim=-1)
            tok = int(cur_logits.argmax().item())
            trace.append([tok, float(lp[tok].item())])
            if step + 1 < decode_steps:
                nxt = torch.tensor([[tok]], dtype=torch.long)
                pos = torch.tensor([[len(prompt_ids) + step]], dtype=torch.long)
                out = model(input_ids=nxt, position_ids=pos, past_key_values=past, use_cache=True)
                past = out.past_key_values
                cur_logits = out.logits[0, -1].float()
    return [prefill_logits, trace]


def run_minimax_m3_vl(payload: dict) -> dict:
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLConfig
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3SparseForConditionalGeneration,
    )

    ckpt_dir = payload["ckpt_dir"]
    raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
    tc = raw_cfg["text_config"]
    vc = raw_cfg["vision_config"]
    compression = vc["img_token_compression_config"]
    cfg = MiniMaxM3VLConfig(
        image_token_index=raw_cfg["image_token_index"],
        video_token_index=raw_cfg["video_token_index"],
        projector_hidden_size=raw_cfg["projector_hidden_size"],
        tie_word_embeddings=raw_cfg["tie_word_embeddings"],
        vision_config={
            "hidden_size": vc["hidden_size"],
            "intermediate_size": vc["intermediate_size"],
            "num_hidden_layers": vc["num_hidden_layers"],
            "num_attention_heads": vc["num_attention_heads"],
            "num_channels": vc["num_channels"],
            "image_size": vc["image_size"],
            "patch_size": vc["patch_size"],
            "temporal_patch_size": compression["temporal_patch_size"],
            "spatial_merge_size": compression["spatial_merge_size"],
            "hidden_act": vc["hidden_act"],
            "layer_norm_eps": vc["layer_norm_eps"],
            "rope_parameters": {"rope_type": "axial", "rope_theta": vc["rope_theta"]},
            "_attn_implementation": "eager",
        },
        text_config=_minimax_m3_text_cfg(tc),
    )
    model = MiniMaxM3SparseForConditionalGeneration(cfg).float().eval()

    raw = load_file(f"{ckpt_dir}/model.safetensors")
    mapped = _map_minimax_m3_text_weights(raw, tc, "model.language_model.")
    for k, v in raw.items():
        if k.startswith("vision_tower.vision_model."):
            sk = k.removeprefix("vision_tower.vision_model.")
            sk = sk.replace("embeddings.patch_embedding.weight", "embeddings.proj.weight")
            sk = sk.replace("encoder.layers.", "layers.")
            mapped["model.vision_tower." + sk] = v.float()
        elif k.startswith("multi_modal_projector."):
            mapped["model." + k] = v.float()
        elif k.startswith("patch_merge_mlp."):
            mapped["model.multi_modal_projector.merge_" + k.removeprefix("patch_merge_mlp.")] = (
                v.float()
            )

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    results = {}
    for case in payload["cases"]:
        ids = torch.tensor([case["ids"]], dtype=torch.long)
        pv = torch.tensor(case["pv"], dtype=torch.float32).reshape(case["pv_shape"])
        grid = torch.tensor([case["grid"]], dtype=torch.long)
        with torch.no_grad():
            tower = model.get_image_features(pv, grid).pooler_output[0]
            if case["is_video"]:
                out = model(
                    input_ids=ids, pixel_values_videos=pv, video_grid_thw=grid, use_cache=False
                )
            else:
                out = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False)
        results[case["key"]] = out.logits[0, -1].float().tolist()
        results[f"{case['key']}_tower"] = tower.flatten().tolist()
    return results


FP8_BLOCK = 128


def _dequantize_blockwise_fp8(raw: dict) -> dict:
    """Read apart from transformers' own dequantizer, which refuses a last block that is not full."""
    out = {}
    for name, value in raw.items():
        if name.endswith(".weight_scale_inv"):
            continue
        scale = raw.get(f"{name}_scale_inv")
        assert (value.dtype == torch.float8_e4m3fn) == (scale is not None), name
        value = value.float()
        if scale is not None:
            rows, cols = value.shape
            assert scale.shape == (-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)), name
            scale = scale.repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
            value = value * scale[:rows, :cols]
        out[name] = value
    return out


def run_blockwise_fp8(payload: dict) -> dict:
    """Any causal LM's blockwise FP8 checkpoint, dequantized to F32 and loaded under its published names."""
    config = json.load(open(f"{payload['ckpt_dir']}/config.json"))
    del config["quantization_config"]
    mtp_layer = f"model.layers.{config['num_hidden_layers']}."
    weights = _dequantize_blockwise_fp8(load_file(f"{payload['ckpt_dir']}/model.safetensors"))
    weights = {k: v.contiguous() for k, v in weights.items() if not k.startswith(mtp_layer)}
    return _greedy_reference(config, weights, payload)


def _greedy_reference(config: dict, weights: dict, payload: dict) -> dict:
    """Logits of a prompt and of cached greedy steps from an F32 checkpoint, with no weight missing or left over."""
    from transformers import AutoModelForCausalLM

    with tempfile.TemporaryDirectory() as dense_dir:
        json.dump(config, open(f"{dense_dir}/config.json", "w"))
        save_file(weights, f"{dense_dir}/model.safetensors", metadata={"format": "pt"})
        model, info = AutoModelForCausalLM.from_pretrained(
            dense_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
    assert not any(info.values()), info
    model.eval()

    ids = torch.tensor([payload["prompt"]], dtype=torch.long)
    tokens, logits, cache = [], [], None
    with torch.no_grad():
        for _ in range(payload["decode_steps"]):
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            rows = out.logits[0][-payload.get("prompt_rows", len(payload["prompt"])) :]
            logits.extend([round(x, 6) for x in row] for row in rows.tolist())
            ids = out.logits[:, -1:].argmax(-1)
            tokens.append(int(ids))
    return {"tokens": tokens, "logits": logits}


INT4_PER_WORD = 8


def _dequantize_packed_int4(raw: dict) -> dict:
    """compressed-tensors' `unpack_from_int32` and its symmetric group dequantization, in F32."""
    out = {}
    for name, value in raw.items():
        if name.endswith((".weight_scale", ".weight_shape")):
            continue
        if not name.endswith(".weight_packed"):
            assert value.dtype in (torch.bfloat16, torch.float32), name
            out[name] = value.float()
            continue
        module = name.removesuffix(".weight_packed")
        rows, cols = raw[f"{module}.weight_shape"].tolist()
        codes = torch.stack([(value >> (4 * i)) & 0xF for i in range(INT4_PER_WORD)], dim=-1)
        codes = codes.reshape(rows, -1)[:, :cols]
        scale = raw[f"{module}.weight_scale"].float()
        out[f"{module}.weight"] = (codes - 8).float() * scale.repeat_interleave(cols // scale.shape[1], 1)
    return out


def run_pack_quantized(payload: dict) -> dict:
    """The text model of a checkpoint with compressed-tensors `pack-quantized` int4 weights, decoded to F32."""
    config = json.load(open(f"{payload['ckpt_dir']}/config.json"))[payload["config"]]
    del config["quantization_config"]
    # Kimi K2's remote code is DeepSeek V3's
    config["model_type"] = {"kimi_k2": "deepseek_v3"}.get(config["model_type"], config["model_type"])
    prefix = payload["prefix"]
    weights = _dequantize_packed_int4(load_file(f"{payload['ckpt_dir']}/model.safetensors"))
    weights = {k.removeprefix(prefix): v.contiguous() for k, v in weights.items() if k.startswith(prefix)}
    return _greedy_reference(config, weights, payload)


MXFP4_GROUP = 32
MXFP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _dequantize_deepseek_v4(raw: dict, block: int = FP8_BLOCK) -> dict:
    """The FP8 and MXFP4 weights of DeepSeek's V4 files in F32, as llama.cpp's converter reads them."""
    values = torch.tensor(MXFP4_VALUES + [-v for v in MXFP4_VALUES])
    out = {}
    for name, value in raw.items():
        if name.endswith(".scale"):
            continue
        scale = raw.get(f"{name.removesuffix('.weight')}.scale")
        assert (value.dtype in (torch.float8_e4m3fn, torch.int8)) == (scale is not None), name
        if scale is None:
            out[name] = value if value.dtype == torch.int64 else value.float()
            continue
        if scale.dtype != torch.float32:
            scale = torch.exp2(scale.view(torch.uint8).float() - 127)
        if value.dtype == torch.int8:
            pairs = value.view(torch.uint8).long()
            value = values[torch.stack([pairs & 0xF, pairs >> 4], dim=-1)].flatten(1)
            scale = scale.repeat_interleave(MXFP4_GROUP, 1)
        else:
            value = value.float()
            # an n-gram table's rows have scales of their own
            high = 1 if scale.shape[0] == value.shape[0] else block
            scale = scale.repeat_interleave(high, 0).repeat_interleave(block, 1)
        out[name] = value * scale[: value.shape[0], : value.shape[1]]
    return out


def run_deepseek_v4(payload: dict) -> dict:
    """DeepSeek V4 from its published layout; transformers has no MTP layer."""
    config = json.load(open(f"{payload['ckpt_dir']}/config.json"))
    del config["quantization_config"], config["expert_dtype"]
    weights = _dequantize_deepseek_v4(load_file(f"{payload['ckpt_dir']}/model.safetensors"))
    weights = {k: v.contiguous() for k, v in weights.items() if not k.startswith("mtp.")}
    return _greedy_reference(config, weights, payload)


def _deepseek_kernels():
    """What `model.py` imports from DeepSeek's `kernel.py`, on the CPU and without its rounding of the K/V to FP8, which
    transformers' V4 leaves out too."""
    kernel = types.ModuleType("kernel")

    def sparse_attn(q, kv, sink, picked, scale):
        rows = torch.gather(kv.unsqueeze(1).expand(-1, q.shape[1], -1, -1), 2,
                            picked.long().clamp_min(0).unsqueeze(-1).expand(-1, -1, -1, kv.shape[-1]))
        scores = torch.einsum("bshd,bskd->bshk", q, rows) * scale
        # V4.1 pads what a row attends to with -1
        scores = scores.masked_fill((picked < 0).unsqueeze(2), -torch.inf)
        scores = torch.cat([scores, sink.view(1, 1, -1, 1).expand(*scores.shape[:3], 1)], -1).softmax(-1)
        return torch.einsum("bshk,bskd->bshd", scores[..., :-1], rows)

    def hc_split_sinkhorn(mixes, scale, base, streams, iterations, eps):
        def biased(first, count, which):
            return mixes[..., first:first + count] * scale[which] + base[first:first + count]

        comb = biased(2 * streams, streams * streams, 2).unflatten(-1, (streams, streams)).softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(iterations - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return biased(0, streams, 0).sigmoid() + eps, 2 * biased(streams, streams, 1).sigmoid(), comb

    kernel.sparse_attn, kernel.hc_split_sinkhorn = sparse_attn, hc_split_sinkhorn
    kernel.act_quant = kernel.fp4_act_quant = lambda *args, **kwargs: None
    kernel.fp8_gemm = kernel.fp4_gemm = None
    return kernel


def run_deepseek_v4_dspark(payload: dict) -> dict:
    """The DSpark drafter of DeepSeek V4 by the `inference/model.py` of its repository (MIT), whose directory
    $DEEPSEEK_V4_INFERENCE names: each sequence's context, then drafts after every row it grows by."""
    sys.modules["kernel"] = _deepseek_kernels()
    sys.path.insert(0, os.environ["DEEPSEEK_V4_INFERENCE"])
    import model as published

    config = json.load(open(f"{payload['ckpt_dir']}/config.json"))
    raw = load_file(f"{payload['ckpt_dir']}/model.safetensors")
    stages = 1 + max(int(name.split(".")[1]) for name in raw if name.startswith("mtp."))
    args = published.ModelArgs(
        max_batch_size=1, max_seq_len=config["max_position_embeddings"], temperature=0, dtype="bf16", scale_dtype="fp32",
        vocab_size=config["vocab_size"], dim=config["hidden_size"], moe_inter_dim=config["moe_intermediate_size"],
        n_layers=config["num_hidden_layers"], n_mtp_layers=stages, n_heads=config["num_attention_heads"],
        n_hash_layers=config["num_hash_layers"], n_routed_experts=config["n_routed_experts"],
        n_activated_experts=config["num_experts_per_tok"], route_scale=config["routed_scaling_factor"],
        swiglu_limit=config["swiglu_limit"], q_lora_rank=config["q_lora_rank"], head_dim=config["head_dim"],
        rope_head_dim=config["qk_rope_head_dim"], norm_eps=config["rms_norm_eps"], o_groups=config["o_groups"],
        o_lora_rank=config["o_lora_rank"], window_size=config["sliding_window"],
        compress_ratios=tuple(config["compress_ratios"]), rope_theta=config["rope_theta"],
        index_n_heads=config["index_n_heads"], index_head_dim=config["index_head_dim"], hc_mult=config["hc_mult"],
        hc_sinkhorn_iters=config["hc_sinkhorn_iters"], hc_eps=config["hc_eps"],
        dspark_block_size=config["dspark_block_size"], dspark_noise_token_id=config["dspark_noise_token_id"],
        dspark_target_layer_ids=tuple(config["dspark_target_layer_ids"]), dspark_markov_rank=config["dspark_markov_rank"],
    )
    model = published.Transformer(args)
    left = model.load_state_dict(_dequantize_deepseek_v4(raw), strict=False)
    # the drafter's embedding and head are the model's
    missing = [name for name in left.missing_keys if not re.fullmatch(r"mtp\.\d+\.(embed|head)\.weight", name)]
    assert not left.unexpected_keys and not missing, left
    return _dspark_drafts(model.float(), payload)


def _dspark_drafts(model, payload: dict) -> dict:
    tapped = load_file(payload["tapped"])
    sequences = []
    for name, first in zip(sorted(tapped), payload["first_rows"]):
        states, drafts = tapped[name], []
        model.forward_spec(torch.tensor([0]), states[:, :first], 0)
        for row in range(first, states.shape[1]):
            anchor = torch.tensor([payload["anchors"][row - first]])
            tokens, logits, _ = model.forward_spec(anchor, states[:, row:row + 1], row)
            drafts.append({"tokens": tokens[0, 1:].tolist(), "logits": logits[0].tolist()})
        sequences.append(drafts)
    return {"sequences": sequences}


def _deepseek_v41(ckpt_dir: str):
    """DeepSeek V4.1 by the `inference/model.py` of its repository (MIT), whose directory $DEEPSEEK_V41_INFERENCE names,
    giving the logits of every position."""
    from tokenizers import Tokenizer

    sys.modules["kernel"] = _deepseek_kernels()
    sys.path.insert(0, os.environ["DEEPSEEK_V41_INFERENCE"])
    import model as published

    class TokenMap:
        backend_tokenizer = Tokenizer.from_file(f"{ckpt_dir}/tokenizer.json")

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size()

    config = json.load(open(f"{ckpt_dir}/config.json"))
    text, rope = config["text_config"], config["text_config"]["rope_scaling"]
    vision = {}
    if "vision_config" in config:
        tower = config["vision_config"]
        vision = dict(
            vision_n_layers=tower["num_hidden_layers"], vision_dim=tower["hidden_size"],
            vision_n_heads=tower["num_attention_heads"], vision_inter_dim=tower["intermediate_size"],
            vision_patch_size=tower["patch_size"], vision_rope_theta=tower["rope_theta"],
            vision_downsample_ratio=tower["downsample_ratio"], vision_max_n_token=tower["max_image_tokens"],
            vision_min_pixels=tower["min_pixels"], vision_max_wh_ratio=tower["max_wh_ratio"],
        )
    args = published.ModelArgs(
        max_batch_size=1, max_seq_len=text["max_position_embeddings"], temperature=0, dtype="bf16", expert_dtype=None,
        vocab_size=text["vocab_size"], dim=text["hidden_size"], moe_inter_dim=text["moe_intermediate_size"],
        n_layers=text["num_hidden_layers"], n_mtp_layers=text["num_nextn_predict_layers"],
        n_heads=text["num_attention_heads"], n_routed_experts=text["n_routed_experts"],
        n_activated_experts=text["num_experts_per_tok"], route_scale=text["routed_scaling_factor"],
        swiglu_limit=text["swiglu_limit"], q_lora_rank=text["q_lora_rank"], head_dim=text["head_dim"],
        rope_head_dim=text["qk_rope_head_dim"], norm_eps=text["rms_norm_eps"], o_groups=text["o_groups"],
        o_lora_rank=text["o_lora_rank"], window_size=text["sliding_window"],
        compress_ratios=tuple(text["compress_ratios"]), kv_source_layers=tuple(text["kv_source_layer_ids"]),
        index_source_layers=tuple(text["index_source_layer_ids"]), compress_rope_theta=text["compress_rope_theta"],
        original_seq_len=rope["original_max_position_embeddings"], rope_theta=text["rope_theta"],
        rope_factor=rope["factor"], beta_fast=rope["beta_fast"], beta_slow=rope["beta_slow"],
        index_n_heads=text["index_n_heads"], index_head_dim=text["index_head_dim"], index_topk=text["index_topk"],
        candidate_source_layer=text["candidate_source_layer_id"], candidate_topk_blocks=text["candidate_topk_blocks"],
        candidate_block_size=text["candidate_block_size"], hc_mult=text["hc_mult"],
        hc_sinkhorn_iters=text["hc_sinkhorn_iters"], hc_eps=text["hc_eps"],
        engram_layer_ids=tuple(text["engram_layer_ids"]), engram_num_embeddings=tuple(text["engram_num_embeddings"]),
        engram_max_ngram_size=text["engram_max_ngram_size"], engram_vocab_size=text["engram_vocab_size"],
        engram_n_heads=text["engram_n_heads"], engram_head_dim=text["engram_head_dim"],
        engram_pad_id=text["engram_pad_token_id"], engram_compressed_vocab_size=text["engram_compressed_vocab_size"],
        image_token_id=config["image_token_id"], dspark_block_size=text["dspark_block_size"],
        dspark_noise_token_id=text["dspark_noise_token_id"],
        dspark_target_layer_ids=tuple(text["dspark_target_layer_ids"]), dspark_markov_rank=text["dspark_markov_rank"],
        dspark_n_routed_experts=text["dspark_n_routed_experts"],
        dspark_n_activated_experts=text["dspark_num_experts_per_tok"], **vision,
    )
    model = published.Transformer(args, TokenMap())
    raw = load_file(f"{ckpt_dir}/model.safetensors")
    weights = _dequantize_deepseek_v4(raw, config["quantization_config"]["weight_block_size"][0])
    for name in [name for name in weights if name.endswith(".engram.embed.weight")]:
        # looked up as stored
        weights[name] = raw[name]
        weights[name.replace("weight", "scale")] = raw[name.replace("weight", "scale")]
    left = model.load_state_dict(weights, strict=False)
    # the drafter's embedding and head are the model's
    missing = [name for name in left.missing_keys if not re.fullmatch(r"mtp\.\d+\.(embed|head)\.weight", name)]
    assert not left.unexpected_keys and not missing, left
    every_row = published.ParallelHead.forward
    published.ParallelHead.forward = lambda head, x, full_logits=True: every_row(head, x, full_logits=True)
    lookup = published.ParallelEngramEmbedding.forward
    published.ParallelEngramEmbedding.forward = lambda table, indices: lookup(table, indices).float()
    return model.float(), args, TokenMap.backend_tokenizer


def run_deepseek_v41(payload: dict) -> dict:
    """Logits of a prompt and of cached greedy steps, of token ids or of a text with images."""
    model, args, tokenizer = _deepseek_v41(payload["ckpt_dir"])
    ids, types, images = payload.get("prompt"), None, None
    if ids is None:
        from image_processor import TEXT, ImageInput, image_token_types, load_image

        ids, types, images = [], [], []
        parts = payload["text"].split(payload["placeholder"])
        for at, part in enumerate(parts):
            encoded = tokenizer.encode(part, add_special_tokens=False).ids
            ids += encoded
            types += [TEXT] * len(encoded)
            if at + 1 < len(parts):
                patches, vit_h, vit_w, llm_h, llm_w = load_image({"url": payload["images"][at]}, args)
                spans = image_token_types(llm_h, llm_w)
                # bf16 rounds the pixels, which are 8 bits
                patches = ((patches.float() + 1) * 127.5).round() / 127.5 - 1
                images.append(ImageInput(len(ids), patches, vit_h, vit_w, spans))
                ids += [args.image_token_id] * spans.numel()
                types += spans.tolist()
        types, images = torch.tensor([types]), [images]
    rows, tokens, logits, past = payload["prompt_rows"], [], [], 0
    given = torch.tensor([ids])
    for _ in range(payload["decode_steps"]):
        _, out, _ = model(given, past, images, types)
        past += given.shape[1]
        logits.extend([round(x, 6) for x in row] for row in out[0, -rows:].tolist())
        tokens.append(int(out[0, -1].argmax()))
        given, images, types = torch.tensor([[tokens[-1]]]), None, None
    return {"tokens": tokens, "logits": logits}


def run_deepseek_v41_dspark(payload: dict) -> dict:
    return _dspark_drafts(_deepseek_v41(payload["ckpt_dir"])[0], payload)


def _gemma3_ids(chat: dict, image_token: int, image_tokens: int) -> list:
    """The tiny fixture's template: byte tokens from 1, its special tokens before the image token."""
    names = ["<bos>", "<eos>", "<pad>", "<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>"]
    special = {name: image_token - len(names) + i for i, name in enumerate(names)}

    def text(value: str) -> list:
        return [byte + 1 for byte in value.encode()]

    ids = [special["<bos>"]]
    for turn in chat["turns"]:
        ids += [special["<start_of_turn>"], *text(turn["role"] + "\n")]
        for _ in turn["images"]:
            ids += [*text("\n\n"), special["<start_of_image>"], *[image_token] * image_tokens]
            ids += [special["<end_of_image>"], *text("\n\n")]
        ids += [*text(turn["text"]), special["<end_of_turn>"], *text("\n")]
    return [*ids, special["<start_of_turn>"], *text("model\n")]


def run_gemma3(payload: dict) -> dict:
    from transformers import Gemma3ForConditionalGeneration

    model = Gemma3ForConditionalGeneration.from_pretrained(
        payload["ckpt_dir"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    image_token = model.config.image_token_id
    softcap = model.config.text_config.final_logit_softcapping
    side = model.config.vision_config.image_size

    def pixels(seed: int):
        rows = [[[(x * 255 // side) ^ seed, y * 255 // side, seed * 37 % 256] for x in range(side)] for y in range(side)]
        return (torch.tensor(rows, dtype=torch.float32) / 255 - 0.5).permute(2, 0, 1) / 0.5

    def answer(ids: list, seeds: list, both_ways: bool) -> tuple:
        given = torch.tensor([ids])
        inputs = {"input_ids": given}
        if seeds:
            inputs["pixel_values"] = torch.stack([pixels(seed) for seed in seeds])
            inputs["token_type_ids"] = (given == image_token).long() * int(both_ways)
        tokens, logits, cache = [], [], None
        with torch.no_grad():
            for _ in range(payload["max_len"]):
                out = model(**inputs, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                # the published model leaves the cap out here, where its text-only class applies it
                logits.append(softcap * torch.tanh(out.logits[0, -1] / softcap))
                tokens.append(int(logits[-1].argmax()))
                inputs = {"input_ids": torch.tensor([tokens[-1:]])}
        return tokens, torch.stack(logits)

    chats, causal_images = [], float("inf")
    for chat in payload["chats"]:
        ids = _gemma3_ids(chat, image_token, model.config.mm_tokens_per_image)
        seeds = [seed for turn in chat["turns"] for seed in turn["images"]]
        tokens, logits = answer(ids, seeds, True)
        chats.append({"ids": ids, "tokens": tokens, "logits": logits.tolist()})
        if seeds:
            _, other = answer(ids, seeds, False)
            apart = (other[0].log_softmax(-1) - logits[0].log_softmax(-1)).abs().max()
            causal_images = min(causal_images, float(apart))
    return {"chats": chats, "causal_images": causal_images}


HANDLERS = {
    "blockwise_fp8": run_blockwise_fp8,
    "deepseek_v4": run_deepseek_v4,
    "deepseek_v4_dspark": run_deepseek_v4_dspark,
    "deepseek_v41": run_deepseek_v41,
    "deepseek_v41_dspark": run_deepseek_v41_dspark,
    "glm4v": run_glm4v,
    "glm5_next": run_glm5_next,
    "glm5_next_vl": run_glm5_next_vl,
    "minimax_01": run_minimax_01,
    "minimax_m2": run_minimax_m2,
    "minimax_m3": run_minimax_m3,
    "minimax_m3_vl": run_minimax_m3_vl,
    "pack_quantized": run_pack_quantized,
    "gemma3": run_gemma3,
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in HANDLERS:
        sys.exit(f"usage: {sys.argv[0]} {{{'|'.join(HANDLERS)}}}")
    payload = json.loads(sys.stdin.read())
    print(json.dumps(HANDLERS[sys.argv[1]](payload)))


if __name__ == "__main__":
    main()
