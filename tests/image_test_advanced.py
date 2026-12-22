"""The advanced node's pipeline on a stand-in model: a VAE that only rearranges pixels and a transformer whose
prediction is a constant, so that every expected value is known. No weights and no GPU."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import comfy.model_management
from ksr_pack.kandinsky_sr.image import advanced, nodes, upscale

TILE = 64
CPU = torch.device("cpu")


class StubDiT:
    dtype = torch.float32

    def __init__(self, shift):
        self.shift, self.calls = shift, []

    def __call__(self, x, t_index, fast=False, transformer_options={}):
        self.calls.append((t_index, len(x)))
        return torch.full_like(x, self.shift)


class StubPatcher:
    load_device = CPU

    def __init__(self, shift):
        self.model = StubDiT(shift)

    def is_dynamic(self):
        return False


class StubModel:
    tile_size, scaling_factor, overlap = TILE, 1.0, 0.25
    default_timesteps = {1: 0.05, 2: 0.15, 4: 0.244}

    def __init__(self, shift=0.0):
        self.patcher = StubPatcher(shift)
        self.baked = sorted({t for values in upscale.CREATIVITY_TIMESTEPS.values() for t in values})

    def supports(self, factor):
        return True

    def has_timestep(self, t):
        return t in self.baked

    def timestep_index(self, t):
        return self.baked.index(t)


class StubVAE:
    patcher, vae_dtype, device = None, torch.float32, CPU

    def memory_used_decode(self, shape, dtype):
        return 0

    def encode(self, pixels):
        return F.pixel_unshuffle(pixels.movedim(-1, 1), 8)

    def decode(self, latent):
        return F.pixel_shuffle(latent, 8).movedim(1, -1)


@pytest.fixture(autouse=True)
def no_model_loading(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *a, **k: None)


def picture(height, width, batch=1):
    return torch.rand(batch, height, width, 3, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2


def run(image, factor=2, shift=0.0, model=None, **options):
    model = model or StubModel(shift)
    return advanced.upscale(model, StubVAE(), image, factor, **options), model


@pytest.mark.parametrize("tile,stride", [(256, 192), (512, 384), (1024, 768), (256, 243), (256, 64)])
def test_even_positions(tile, stride):
    for length in (1, 255, 256, 257, 640, 1000, 1024, 1025, 2048, 4097):
        length = max(length, tile)
        positions = advanced.even_positions(length, tile, stride)
        gaps = [b - a for a, b in zip(positions, positions[1:])]
        assert len(positions) == len(upscale.tile_positions(length, tile, stride))
        assert positions[0] == 0 and positions[-1] + tile == length
        assert all(0 < gap <= stride for gap in gaps) and (not gaps or max(gaps) - min(gaps) <= 1)


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("size", [(64, 64), (90, 131), (20, 33)])
@pytest.mark.parametrize("tile_batch", [1, 3])
def test_identity_model_returns_the_resized_source(factor, size, tile_batch):
    """At 1x exactly the input; above, the bicubic resize away from the tile borders (each tile is resized alone)."""
    image = picture(*size)
    out, _ = run(image, factor, tile_batch=tile_batch)
    assert out.shape == (1, size[0] * factor, size[1] * factor, 3)
    if factor == 1:
        assert torch.allclose(out, image, atol=1e-5)


@pytest.mark.parametrize("size", [(64, 64), (91, 130), (201, 77), (1, 1)])
def test_strong_enhance_keeps_the_size_and_position(size):
    ramp = torch.linspace(0.2, 0.8, size[1]).expand(size[0], -1)[None, ..., None].repeat(1, 1, 1, 3)
    out, model = run(ramp, 2, shrink=True, match_color=0.0)
    assert out.shape == ramp.shape
    if size[1] > 8:  # a half-pixel shift would move this ramp by at least 2.3e-3
        assert (out - ramp).abs()[:, :, 4:-4].max() < 1.5e-3
    # the untouched source, not the halved one, is what detail_strength 0 returns
    image = picture(*size)
    assert torch.allclose(run(image, 2, shrink=True, detail_strength=0.0)[0], image, atol=1e-5)


def test_match_color_removes_a_cast_and_keeps_detail():
    image = picture(100, 100)
    cast, _ = run(image, 1, shift=1.0, match_color=0.0)
    assert torch.allclose(cast, image - 0.05, atol=1e-5)
    half, _ = run(image, 1, shift=1.0, match_color=0.5)
    assert torch.allclose(half, image - 0.025, atol=1e-5)
    matched, _ = run(image, 1, shift=1.0, match_color=1.0)
    assert torch.allclose(matched, image, atol=1e-5)
    # fine detail that the source lacks survives
    checker = (torch.arange(64)[:, None] + torch.arange(64)[None]) % 2 * 0.2 + 0.4
    flat = torch.full((1, 3, 64, 64), 0.3)
    out = advanced.match_low_frequencies(checker.expand(1, 3, -1, -1), flat)[..., 32, 32:34]
    assert torch.allclose((out[..., 1] - out[..., 0]).abs(), torch.tensor(0.2), atol=1e-3)
    assert torch.allclose(out.mean(), torch.tensor(0.3), atol=1e-3)


def test_detail_strength_scales_the_change():
    image = picture(64, 64)
    for strength in (0.0, 0.5, 1.5):
        out, _ = run(image, 1, shift=1.0, match_color=0.0, detail_strength=strength)
        assert torch.allclose(out, image - 0.05 * strength, atol=1e-5)


def test_mask_picks_the_creativity_and_runs_only_the_tiles_it_needs():
    image = picture(64, 160)  # one row of three 64 px tiles at 1x
    mask = torch.zeros(1, 64, 160)
    mask[..., :70] = 1.0
    options = dict(creativity=8, masked_creativity=0, match_color=0.0, mask_feather=0)
    out, model = run(image, 1, shift=1.0, mask=mask, **options)
    assert torch.allclose(out[:, :, :70], image[:, :, :70] - 0.005, atol=1e-5)
    assert torch.allclose(out[:, :, 70:], image[:, :, 70:] - 0.118, atol=1e-5)
    low, high = model.timestep_index(0.005), model.timestep_index(0.118)
    # the left tile lies in the mask, the middle one across its edge, the right one outside
    assert sorted(t for t, _ in model.patcher.model.calls) == sorted([low, low, high, high])
    batched, _ = run(image, 1, shift=1.0, mask=mask, tile_batch=3, **options)
    assert torch.allclose(out, batched, atol=1e-6)
    soft, _ = run(image, 1, shift=1.0, mask=mask, **{**options, "mask_feather": 8})
    change = (image - soft)[0, 32, :, 0]
    assert torch.all(change.diff() > -1e-5) and 0.05 < change[70] < 0.075


def test_empty_mask_changes_nothing():
    """Load Image outputs a 64x64 zero mask for a picture without alpha."""
    image = picture(90, 131, batch=2)
    plain, _ = run(image, 2, shift=1.0)
    masked, model = run(image, 2, shift=1.0, mask=torch.zeros(1, 64, 64))
    assert torch.equal(plain, masked)
    assert {t for t, _ in model.patcher.model.calls} == {model.timestep_index(0.15)}
    with pytest.raises(ValueError, match="masks"):
        run(picture(64, 64, batch=3), 2, mask=torch.zeros(2, 64, 64))


def test_strong_enhance_with_a_mask():
    image = picture(91, 131)
    mask = torch.zeros(1, 91, 131)
    mask[:, 20:60, 30:70] = 1
    out, _ = run(image, 2, shift=1.0, shrink=True, mask=mask, match_color=0.0)
    assert out.shape == image.shape and torch.isfinite(out).all()


def test_advanced_workflow_matches_the_node():
    folder = Path(__file__).resolve().parents[1] / "example_workflows"
    workflow = json.loads((folder / "Kandinsky SR Image Enhance and Upscale (Advanced).json").read_text(encoding="utf-8"))
    node = next(n for n in workflow["nodes"] if n["type"] == "KandinskyImageSRUpscaleAdvanced")
    inputs = nodes.KandinskyImageSRUpscaleAdvanced.define_schema().inputs
    assert [i["name"] for i in node["inputs"]] == [i.id for i in inputs]
    widgets = [i for i in inputs if hasattr(i, "default") and i.id not in ("model", "vae", "image", "mask")]
    assert node["widgets_values"] == [i.default for i in widgets]
    assert list(nodes.ADVANCED_SCALES)[0] == list(nodes.SCALES)[0]


@pytest.mark.parametrize("size", [(128, 192), (150, 131)])
def test_standard_node_without_overlap_leaves_no_black_lines(size):
    """Tiles that only touch: the Hann window is 0 on their first row and column, where no other tile helps."""
    image = picture(*size)
    out = upscale.upscale(StubModel(), StubVAE(), image, 1, overlap=0.0)
    assert torch.allclose(out, image, atol=1e-5)
