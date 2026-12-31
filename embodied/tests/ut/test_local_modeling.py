# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Compare small training backbones against the pinned libraries without downloading assets."""

import pytest
import torch

from torch.testing import assert_close


def _check_gradients(reference, candidate, inputs, output):
    left, right = output(reference(**inputs)), output(candidate(**inputs))
    assert_close(left, right, rtol=0, atol=0)
    left.sum().backward()
    right.sum().backward()
    for name, weight in reference.named_parameters():
        assert_close(weight.grad, candidate.get_parameter(name).grad, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("video", [False, True])
def test_qwen3_vl_packed_features(tmp_path, video):
    """Multiple camera grids, both DeepStack merges, checkpoint reload and backward."""
    hf = pytest.importorskip("transformers", minversion="4.57.1")
    from embodied.models.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    config = hf.Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=16, intermediate_size=48,
                         rope_scaling=dict(rope_type="default", mrope_section=[4, 2, 2], mrope_interleaved=True)),
        vision_config=dict(hidden_size=32, intermediate_size=48, depth=2, num_heads=4, patch_size=2,
                           temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=32,
                           num_position_embeddings=16, deepstack_visual_indexes=[0, 1]),
        image_token_id=54, video_token_id=55, vision_start_token_id=53, vision_end_token_id=56,
        tie_word_embeddings=False,
    )
    reference = hf.Qwen3VLForConditionalGeneration(config)
    reference.save_pretrained(tmp_path)
    model, info = Qwen3VLForConditionalGeneration.from_pretrained(
        tmp_path, output_loading_info=True, attn_implementation="sdpa",
    )
    assert not any(info.values())
    ids = torch.tensor([[1, 53, 54, 54, 54, 54, 56, 53, 54, 56, 2]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(20, 24),
                  image_grid_thw=torch.tensor([[1, 4, 4], [1, 2, 2]]), use_cache=False)
    if video:
        inputs["input_ids"] = ids.masked_fill(ids == 54, 55)
        inputs["video_grid_thw"] = inputs.pop("image_grid_thw")
        inputs["pixel_values_videos"] = inputs.pop("pixel_values")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if int(hf.__version__.split(".")[0]) >= 5:
        inputs["mm_token_type_ids"] = (ids == 54).int() * (2 if video else 1)
    _check_gradients(reference, model.train(), inputs, lambda out: out.logits)
    with pytest.raises(ValueError, match="token count"):
        model(**dict(inputs, input_ids=ids.masked_fill(ids == 54, 2)))
    if not video and int(hf.__version__.split(".")[0]) >= 5:
        from embodied.models.groot_n17.isaac import position_weights

        visual = model.model.visual
        visual.position_weights = position_weights
        grid = inputs["image_grid_thw"]
        x = torch.rand(20, 32, dtype=torch.bfloat16)
        indices, weights = position_weights(grid, 4, 2)
        expected = x.float() + (visual.pos_embed(indices) * weights[:, :, None]).sum(1)
        assert_close(visual._positions(x, grid)[0], expected, atol=0, rtol=0)


def test_paligemma_prefix_cache():
    """Check projected SigLIP patches and every layer used by cached action inference."""
    hf = pytest.importorskip("transformers", minversion="5.22.2")
    from transformers.initialization import no_init_weights

    from embodied.models.pi05.modeling_gemma import PaliGemmaModel

    cfg = hf.PaliGemmaConfig(
        text_config=dict(hidden_size=32, intermediate_size=48, num_attention_heads=2, num_key_value_heads=1,
                         num_hidden_layers=2, head_dim=16, vocab_size=64, hidden_act="gelu_pytorch_tanh"),
        vision_config=dict(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_hidden_layers=2,
                           image_size=8, patch_size=2, vision_use_head=False),
        projection_dim=32, hidden_size=32, image_token_index=64,
    )
    reference = hf.PaliGemmaModel(cfg)
    reference.language_model.set_attn_implementation("eager")
    with no_init_weights():
        model = PaliGemmaModel(cfg)
    model.load_state_dict(reference.state_dict(), strict=True)
    frames = torch.rand(2, 3, 8, 8)
    expected = reference.get_image_features(frames).pooler_output
    assert_close(model.get_image_features(frames).pooler_output, expected, rtol=0, atol=0)
    inputs = dict(inputs_embeds=expected, position_ids=torch.arange(16).expand(2, -1),
                  attention_mask=torch.zeros(2, 1, 16, 16), use_cache=True)
    left, right = reference.language_model(**inputs), model.language_model(**inputs)
    assert_close(left.last_hidden_state, right.last_hidden_state, rtol=0, atol=0)
    for a, b in zip(left.past_key_values.layers, right.past_key_values.layers, strict=True):
        assert_close(a.keys, b.keys, rtol=0, atol=0)
        assert_close(a.values, b.values, rtol=0, atol=0)


def test_edge_video_gradients(tmp_path):
    """Exercise both attention paths, latent packing and checkpointed generation blocks."""
    hf = pytest.importorskip("diffusers.models.transformers.transformer_cosmos3")
    from embodied.models.modeling_cosmos3 import Cosmos3OmniTransformer

    reference = hf.Cosmos3OmniTransformer(
        rms_norm_eps=1e-5, rope_theta=100000000., hidden_size=32, intermediate_size=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, latent_channel=2,
        latent_patch_size=2, patch_latent_dim=8, num_hidden_layers=2, hidden_act="relu2",
        qk_norm_for_text=False, use_und_k_norm_for_gen=True, rope_axes_dim=[4, 2, 2], vocab_size=64,
    )
    reference.save_pretrained(tmp_path)
    model = Cosmos3OmniTransformer.from_pretrained(tmp_path)
    model.enable_gradient_checkpointing()
    inputs = dict(vision_tokens=[torch.randn(1, 2, 2, 4, 4)], vision_token_shapes=[(2, 2, 2)],
                  vision_noisy_frame_indexes=[torch.arange(2)], vision_timesteps=torch.arange(8).float(),
                  text_indexes=torch.arange(3), input_ids=torch.tensor([1, 2, 3]),
                  position_ids=torch.arange(11).expand(3, -1), und_len=3, sequence_length=11,
                  vision_sequence_indexes=torch.arange(3, 11), vision_mse_loss_indexes=torch.arange(3, 11))
    _check_gradients(reference, model.train(), inputs, lambda out: out.sample[0])


def test_edge_siglip2_snapshot_type():
    """The snapshot names its own vision model but provides SigLIP2 spatial patches."""
    hf = pytest.importorskip("transformers", minversion="4.57.1")
    if int(hf.__version__.split(".")[0]) != 4:
        pytest.skip("The Edge Reasoner reference uses Transformers 4.57.1")
    from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionConfig, Siglip2VisionTransformer

    from embodied.models.modeling_siglip import SiglipVisionModel

    cfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_hidden_layers=2,
                              patch_size=2, num_patches=16, vision_use_head=False, model_type="cosmos3_edge_vision")
    cfg._attn_implementation = "sdpa"
    reference = Siglip2VisionTransformer(cfg)
    model = SiglipVisionModel(cfg)
    model.load_state_dict(reference.state_dict(), strict=True)
    pixels = torch.randn(2, 8, 12)
    shapes = torch.tensor([[2, 4], [4, 2]])
    expected = reference(pixels, attention_mask=None, spatial_shapes=shapes)
    assert_close(model(pixels, spatial_shapes=shapes).last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
