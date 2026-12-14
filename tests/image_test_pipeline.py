"""Image SR checks that need no weights: tile geometry, windows, RoPE and one tiny block against the reference.

    python -m pytest custom_nodes/ComfyUI-KandinskySR-Image/tests   (from the ComfyUI folder, with its Python)

The reference comparisons import a clone of github.com/kandinskylab/kandinsky-image-sr from dev/ref/ and skip when it
is missing.
"""
import importlib
import math
import sys
from pathlib import Path

import pytest
import torch

import comfy.ops
from ksr_pack.kandinsky_sr.image import model as image_model
from ksr_pack.kandinsky_sr.image import loader, upscale

REF = Path(__file__).resolve().parents[1] / "dev/ref/kandinsky-image-sr/src"


def reference(name):
    if not REF.exists():
        pytest.skip("reference clone not present")
    sys.path.insert(0, str(REF))
    return importlib.import_module(f"kandinsky_image_sr.{name}")


@pytest.mark.parametrize("height,width,factor,grid", [(1024, 1024, 2, (3, 3)), (1024, 1024, 4, (5, 5)), (424, 640, 4, (2, 3)),
                                                      (2048, 2048, 4, (11, 11)), (100, 300, 2, (1, 1)), (100, 300, 4, (1, 2)),
                                                      (1024, 1024, 1, (1, 1)), (2048, 1536, 1, (3, 2)), (300, 200, 1, (1, 1))])
def test_tile_grid(height, width, factor, grid):
    lq_tile, tops, lefts = upscale.tile_grid(height, width, factor)
    assert lq_tile == 1024 // factor and (len(tops), len(lefts)) == grid
    assert tops[-1] + lq_tile == max(height, lq_tile) and lefts[-1] + lq_tile == max(width, lq_tile)


def test_tile_positions_match_reference():
    tiling = reference("tiling")
    for length in (1, 255, 256, 257, 424, 640, 1000, 1024, 2048, 4097):
        for tile, stride in ((256, 192), (512, 384)):
            assert upscale.tile_positions(length, tile, stride) == tiling.tile_positions(length, tile, stride)


def test_windows_match_reference():
    tiling = reference("tiling")
    for edges in ((0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1), (1, 1, 0, 0)):
        ours = upscale.window(64, *edges, device="cpu")
        theirs = tiling.boundary_aware_window(64, 64, top=edges[0], bottom=edges[1], left=edges[2], right=edges[3], device="cpu")
        assert torch.equal(ours, theirs)


def test_rope_matches_reference():
    from diffusers.models.transformers.transformer_kandinsky import Kandinsky5RoPE3D
    rope = Kandinsky5RoPE3D((32, 48, 48))
    h, w = 8, 6
    theirs = rope((1, 1, h, w), (torch.arange(1), torch.arange(h), torch.arange(w))).flatten(1, 3)
    ours = image_model.rope_freqs((32, 48, 48), (h, w), "cpu")
    assert torch.equal(ours.squeeze(2), theirs.squeeze(-4))


# the x2/x4 release's 19 baked timesteps, and the x1 release's 26 (those plus the x1 and legacy x1 presets)
BAKED_X2_X4 = (0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312,
               0.346, 0.38)
BAKED_X1 = tuple(sorted(BAKED_X2_X4 + (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05)))


class StubModel:
    """The settings side of loader.ImageSR, without weights."""

    def __init__(self, baked, factors, defaults):
        self.baked_timesteps, self.upscale_factors, self.default_timesteps = list(baked), tuple(factors), defaults

    supports = loader.ImageSR.supports
    has_timestep = loader.ImageSR.has_timestep
    timestep_index = loader.ImageSR.timestep_index


def test_creativity_tables_are_baked():
    assert len(BAKED_X1) == 26
    for factor, values in upscale.CREATIVITY_TIMESTEPS.items():
        baked = BAKED_X1 if factor == 1 else BAKED_X2_X4
        assert len(values) == 9 and all(any(abs(v - b) <= 1e-6 for b in baked) for v in values)
    assert all(any(abs(v - b) <= 1e-6 for b in BAKED_X1) for v in upscale.LEGACY_X1_CREATIVITY_TIMESTEPS)
    assert upscale.CREATIVITY_TIMESTEPS[1][4] == 0.05
    assert upscale.CREATIVITY_TIMESTEPS[2][4] == 0.15 and upscale.CREATIVITY_TIMESTEPS[4][4] == 0.244


def test_creativity_tables_match_reference():
    pipeline = reference("pipeline")
    assert upscale.CREATIVITY_TIMESTEPS == pipeline.CREATIVITY_TIMESTEPS
    assert upscale.LEGACY_X1_CREATIVITY_TIMESTEPS == pipeline.LEGACY_X1_CREATIVITY_TIMESTEPS


def test_enhance_timesteps():
    x1 = StubModel(BAKED_X1, (1, 2, 4), {1: 0.05, 2: 0.15, 4: 0.244})
    assert [upscale.creativity_timestep(x1, 1, c) for c in range(9)] == list(upscale.CREATIVITY_TIMESTEPS[1])
    assert upscale.creativity_timestep(x1, 4, 4) == 0.244
    legacy = StubModel(BAKED_X1, (1, 2, 4), {1: 0.025, 2: 0.15, 4: 0.244})
    assert upscale.creativity_timestep(legacy, 1, 4) == 0.025 and upscale.creativity_timestep(legacy, 1, 8) == 0.10
    old = StubModel(BAKED_X2_X4, (2, 4), {2: 0.15, 4: 0.244})
    assert upscale.creativity_timestep(old, 2, 0) == 0.07
    with pytest.raises(ValueError, match="x1"):
        upscale.creativity_timestep(old, 1, 4)
    with pytest.raises(ValueError):
        upscale.creativity_timestep(x1, 3, 4)


def test_tiny_model_matches_reference_fp32():
    """A 2-block model at small width against the reference transformer class, float32 on the CPU."""
    baked = reference("baked_transformer")
    torch.manual_seed(0)
    cfg = dict(in_visual_dim=16, out_visual_dim=16, time_dim=32, patch_size=(1, 2, 2), model_dim=256, ff_dim=512,
               num_visual_blocks=2, axes_dims=(32, 48, 48))
    ref = baked.KandinskyImageSRBakedTransformer3DModel(**cfg, baked_timesteps=(0.15, 0.244), baked_latent_size=16).eval()
    for p in list(ref.parameters()) + list(ref.buffers()):
        if p.dtype == torch.float32 and p.ndim > 0:
            p.data.normal_(0, 0.05)
    ref.set_attention_backend("native")
    ours = image_model.KandinskyImageSR(**cfg, num_timesteps=2, dtype=torch.float32, operations=comfy.ops.manual_cast)
    missing = ours.load_state_dict(ref.state_dict(), strict=True)
    assert not missing.missing_keys and not missing.unexpected_keys
    x = torch.randn(2, 16, 16, 16)
    with torch.inference_mode():
        theirs = ref(hidden_states=x.permute(0, 2, 3, 1).unsqueeze(1), encoder_hidden_states=None,
                     timestep=torch.full((2,), 244.0), pooled_projections=None,
                     visual_rope_pos=(torch.arange(1), torch.arange(8), torch.arange(8)), text_rope_pos=None, return_dict=False)
        got = ours(x, 1)
    theirs = theirs.squeeze(1).permute(0, 3, 1, 2)
    assert got.shape == theirs.shape
    # the reference rounds q and k to bf16 after RoPE even in float32 (tk.py:312); the port follows the input dtype
    assert (got - theirs).abs().max() / theirs.abs().max() < 2e-2
    assert math.isfinite(got.abs().sum().item())


def test_node_schemas():
    from ksr_pack.kandinsky_sr.image import nodes
    assert nodes.LoadKandinskyImageSRModel.define_schema().display_name.endswith(f"(v{loader.VERSION})")
    assert [n.define_schema().node_id for n in nodes.NODES] == ["KandinskyImageSRLoader", "KandinskyImageSRUpscale"]
    inputs = {i.id: i for i in nodes.KandinskyImageSRUpscale.define_schema().inputs}
    assert list(inputs) == ["model", "vae", "image", "scale", "creativity", "tile_batch_size", "kernels", "overlap",
                            "output_size", "multiple", "pixels"]
    assert inputs["overlap"].default == 0.25 and inputs["output_size"].default == "none"
    assert inputs["creativity"].default == 4 and inputs["scale"].default == "4x"
    assert nodes.SCALES == {"1x (enhance)": 1, "2x": 2, "4x": 4} and list(nodes.SCALES) == inputs["scale"].options


def test_fast_vae_view_leaves_the_decoder_alone():
    from comfy.ldm.modules.diffusionmodules.model import Decoder
    from ksr_pack.kandinsky_sr.image import vae_fast
    decoder = Decoder(ch=32, out_ch=3, ch_mult=[1, 2], num_res_blocks=1, attn_resolutions=[], in_channels=3,
                      resolution=32, z_channels=4)
    flags = {n: (getattr(m, "fused_norm", None), getattr(m, "comfy_cast_weights", None)) for n, m in decoder.named_modules()}
    view = vae_fast._fused_view(decoder)
    assert view is not decoder and view.fused_norm and all(getattr(m, "fused_norm", True) for m in view.modules())
    assert flags == {n: (getattr(m, "fused_norm", None), getattr(m, "comfy_cast_weights", None)) for n, m in decoder.named_modules()}
    assert all(a is b for a, b in zip(view.parameters(), decoder.parameters()))


def test_tiny_baked_modulation_model_matches_reference():
    """The current release's layout: each block's modulation baked into visual_modulation_table (bf16)."""
    baked = reference("baked_transformer")
    torch.manual_seed(0)
    cfg = dict(in_visual_dim=16, out_visual_dim=16, time_dim=32, patch_size=(1, 2, 2), model_dim=256, ff_dim=512,
               num_visual_blocks=2, axes_dims=(32, 48, 48))
    ref = baked.KandinskyImageSRBakedTransformer3DModel(**cfg, baked_timesteps=(0.15, 0.244), baked_latent_size=16,
                                                       baked_visual_modulation=True).eval()
    for p in list(ref.parameters()) + list(ref.buffers()):
        if p.dtype in (torch.float32, torch.bfloat16) and p.ndim > 0:
            p.data.normal_(0, 0.05)
    ref.set_attention_backend("native")
    assert all(b.visual_modulation is None for b in ref.visual_transformer_blocks)
    ours = image_model.KandinskyImageSR(**cfg, num_timesteps=2, baked_visual_modulation=True, dtype=torch.float32,
                                        operations=comfy.ops.manual_cast)
    result = ours.load_state_dict(ref.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    x = torch.randn(1, 16, 16, 16)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        theirs = ref(hidden_states=x.permute(0, 2, 3, 1).unsqueeze(1).bfloat16(), encoder_hidden_states=None,
                     timestep=torch.full((1,), 244.0), pooled_projections=None,
                     visual_rope_pos=(torch.arange(1), torch.arange(8), torch.arange(8)), text_rope_pos=None, return_dict=False)
    with torch.inference_mode():
        got = ours(x, 1).float()
    theirs = theirs.squeeze(1).permute(0, 3, 1, 2).float()
    assert got.shape == theirs.shape
    assert (got - theirs).abs().max() / theirs.abs().max() < 5e-2


def test_output_size():
    assert upscale.output_size(400, 600, "none") is None
    assert upscale.output_size(400, 600, "multiple of input", 2.5) == (1000, 1500)
    assert upscale.output_size(400, 600, "multiple of input", 0.5) == (200, 300)
    assert upscale.output_size(400, 600, "width", pixels=1200) == (800, 1200)
    assert upscale.output_size(400, 600, "height", pixels=1000) == (1000, 1500)
    with pytest.raises(ValueError):
        upscale.output_size(400, 600, "multiple of input", 0)


def test_resize():
    images = torch.rand(2, 40, 60, 3)
    assert upscale.resize(images, None) is images
    out = upscale.resize(images, (20, 30))
    assert out.shape == (2, 20, 30, 3) and out.min() >= 0 and out.max() <= 1
    assert upscale.resize(images, (100, 150)).shape == (2, 100, 150, 3)
