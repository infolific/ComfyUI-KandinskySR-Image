"""The loader on files laid out as kandinskylab's releases, built small and random on the CPU: the BF16 release folder
(sharded transformer, model_index.json, Diffusers FLUX VAE), the INT8 ConvRot file, and the model list.

    cd <ComfyUI> && python -m pytest <this pack>/tests/image_test_release.py
"""
import json

import pytest
import torch
from safetensors.torch import save_file

import comfy.ops
from ksr_pack.kandinsky_sr.image import loader
from ksr_pack.kandinsky_sr.image import model as image_model

BAKED = [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.15, 0.244]
CONFIG = {"_class_name": "KandinskyImageSRBakedTransformer3DModel", "in_visual_dim": 16, "out_visual_dim": 16, "time_dim": 32,
          "patch_size": [1, 2, 2], "model_dim": 256, "ff_dim": 512, "num_visual_blocks": 2, "axes_dims": [32, 48, 48],
          "visual_cond": False, "baked_latent_size": 128, "baked_timesteps": BAKED, "in_text_dim": 3584}
MODEL_INDEX = {"_class_name": "KandinskyImageSRPipeline", "upscale_factors": [1, 2, 4],
               "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244}, "tile_size": 1024, "overlap": 0.25}


def tiny_state(baked_visual_modulation=False):
    torch.manual_seed(0)
    arch = {k: CONFIG[k] for k in loader.ARCH_KEYS if k not in ("visual_cond", "baked_latent_size")}
    net = image_model.KandinskyImageSR(**arch, num_timesteps=len(BAKED), baked_visual_modulation=baked_visual_modulation,
                                       dtype=torch.float32, operations=comfy.ops.manual_cast)
    for p in net.parameters():
        p.data.normal_(0, 0.05)
    # the release's dtypes: tables and modulation float32, the rest bf16
    return {k: v.clone() if k.endswith(loader.FP32_KEYS) or ("modulation" in k and not k.endswith("_table")) else v.to(torch.bfloat16)
            for k, v in net.state_dict().items()}


def write_release_folder(path, state, config=CONFIG):
    tdir = path / "transformer"
    tdir.mkdir(parents=True)
    keys = sorted(state)
    shards = {"diffusion_pytorch_model-00001-of-00002.safetensors": keys[: len(keys) // 2],
              "diffusion_pytorch_model-00002-of-00002.safetensors": keys[len(keys) // 2:]}
    for name, part in shards.items():
        save_file({k: state[k].contiguous() for k in part}, str(tdir / name))
    index = {"metadata": {}, "weight_map": {k: name for name, part in shards.items() for k in part}}
    (tdir / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
    (tdir / "config.json").write_text(json.dumps(config))
    (path / "model_index.json").write_text(json.dumps(MODEL_INDEX))
    return path


def forward(imagesr, x, t_index):
    with torch.inference_mode():
        return imagesr.patcher.model(x.to(torch.bfloat16), t_index).float()


@pytest.mark.parametrize("baked_modulation,config_flag", [(False, False), (True, True), (True, False)])
def test_release_folder_loads_as_is(tmp_path, baked_modulation, config_flag):
    """baked_modulation: the current release, whose blocks carry visual_modulation_table instead of the linear. The
    layout follows the weights even when the config does not say so (config_flag False)."""
    state = tiny_state(baked_modulation)
    assert any(k.endswith("visual_modulation_table") for k in state) == baked_modulation
    config = dict(CONFIG, baked_visual_modulation=True) if config_flag else CONFIG
    folder = write_release_folder(tmp_path / "Kandinsky-ImageSR-2.0", state, config)
    imagesr = loader.load(str(folder))
    assert imagesr.vae is None  # this folder has no vae/
    assert imagesr.upscale_factors == (1, 2, 4) and imagesr.tile_size == 1024 and imagesr.overlap == 0.25
    assert imagesr.default_timesteps == {1: 0.05, 2: 0.15, 4: 0.244} and imagesr.baked_timesteps == BAKED
    assert abs(imagesr.scaling_factor - 0.3611) < 1e-6
    loaded = imagesr.patcher.model.state_dict()
    for k, v in state.items():
        expected = v.float() if k.endswith(loader.FP32_KEYS) else v.to(torch.bfloat16)
        assert torch.equal(loaded[k].to(expected.dtype), expected), k
    x = torch.randn(1, 16, 16, 16)
    assert torch.isfinite(forward(imagesr, x, 6)).all()


def test_convrot_file_loads_as_is(tmp_path):
    TensorWiseINT8Layout = pytest.importorskip("comfy_kitchen.tensor.int8").TensorWiseINT8Layout
    state = tiny_state()
    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()),
                          dtype=torch.uint8)
    tensors, quantized = {}, []
    for k, v in state.items():
        layer = k[: -len(".weight")]
        if k.endswith(".weight") and k.startswith("visual_transformer_blocks.") and (".self_attention.to_" in k or
                                                                                     ".self_attention.out_layer" in k or ".feed_forward." in k):
            q, params = TensorWiseINT8Layout.quantize(v.float(), per_channel=True, convrot=True, convrot_groupsize=256)
            tensors[k] = q
            tensors[layer + ".weight_scale"] = params.scale.flatten()  # the release stores one scale per row, [N]
            tensors[layer + ".comfy_quant"] = marker.clone()
            quantized.append(layer)
        else:
            tensors[k] = v.contiguous()
    config = {k: v for k, v in CONFIG.items() if not k.startswith("_")}
    path = tmp_path / "Kandinsky-ImageSR-2.0-INT8-ConvRot" / "imagesr_int8_convrot.safetensors"
    path.parent.mkdir()
    save_file(tensors, str(path), metadata={loader.CONVROT_CONFIG_KEY: json.dumps(config, sort_keys=True)})

    imagesr = loader.load(str(path))
    assert imagesr.vae is None and imagesr.upscale_factors == (1, 2, 4) and imagesr.tile_size == 1024
    assert imagesr.default_timesteps == {1: 0.05, 2: 0.15, 4: 0.244}
    model = imagesr.patcher.model
    from comfy.quant_ops import QuantizedTensor
    assert len(quantized) == 12 and all(isinstance(model.get_submodule(l).weight, QuantizedTensor) for l in quantized)
    # a 1-row-per-scale weight dequantizes back near the original
    l = quantized[0]
    w = model.get_submodule(l).weight.dequantize().float()
    ref = state[l + ".weight"].float()
    assert (w - ref).norm() / ref.norm() < 0.05


def test_x1_factor_follows_the_baked_timesteps():
    without_x1 = dict(CONFIG, baked_timesteps=[0.07, 0.15, 0.244])
    assert loader._settings_from_config(without_x1)["upscale_factors"] == [2, 4]
    assert loader._settings_from_config(CONFIG)["upscale_factors"] == [1, 2, 4]


def test_find_models(tmp_path):
    write_release_folder(tmp_path / "Kandinsky-ImageSR-2.0", tiny_state())
    (tmp_path / "Kandinsky-ImageSR-2.0-INT8-ConvRot").mkdir()
    (tmp_path / "Kandinsky-ImageSR-2.0-INT8-ConvRot" / "model.safetensors").write_bytes(b"")
    (tmp_path / "kandinsky_image_sr_2.0_bf16.safetensors").write_bytes(b"")
    (tmp_path / "flux1-dev.safetensors").write_bytes(b"")
    found = loader.find_models([str(tmp_path)])
    assert found == ["Kandinsky-ImageSR-2.0", "Kandinsky-ImageSR-2.0-INT8-ConvRot/model.safetensors",
                     "kandinsky_image_sr_2.0_bf16.safetensors"]
    assert loader.resolve("Kandinsky-ImageSR-2.0", [str(tmp_path)]) == str(tmp_path / "Kandinsky-ImageSR-2.0")


def test_release_vae_loads(tmp_path):
    """The release's vae/ is the FLUX.1 VAE in Diffusers layout; ComfyUI converts it on load."""
    diffusers = pytest.importorskip("diffusers")
    vae = diffusers.AutoencoderKL(in_channels=3, out_channels=3, latent_channels=16, block_out_channels=(128, 256, 512, 512),
                                  down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                                  layers_per_block=2, scaling_factor=0.3611, shift_factor=0.1159, use_quant_conv=False,
                                  use_post_quant_conv=False)
    vae.save_pretrained(str(tmp_path / "vae"))
    loaded = loader.load_release_vae(str(tmp_path))
    assert loaded is not None and loaded.latent_channels == 16
    pixels = torch.rand(1, 64, 64, 3)
    assert loaded.encode(pixels).shape[1:] == (16, 8, 8)


def test_find_models_lists_each_name_once(tmp_path):
    """The same models folder reached twice (extra model paths, models/unet), and a second root with its own copy of a
    release folder, list each name once; files inside vae/ are never models."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_release_folder(a / "Kandinsky-ImageSR-2.0", tiny_state())
    write_release_folder(b / "Kandinsky-ImageSR-2.0", tiny_state())
    int8 = a / "Kandinsky-ImageSR-2.0-INT8-ConvRot"
    (int8 / "vae").mkdir(parents=True)
    (int8 / "model.safetensors").write_bytes(b"")
    (int8 / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    roots = [str(a), str(a) + "/", str(b), str(tmp_path / "missing")]
    assert loader.find_models(roots) == ["Kandinsky-ImageSR-2.0", "Kandinsky-ImageSR-2.0-INT8-ConvRot/model.safetensors"]


def test_describe_models_shows_every_path(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_release_folder(a / "Kandinsky-ImageSR-2.0", tiny_state())
    write_release_folder(b / "Kandinsky-ImageSR-2.0", tiny_state())
    report = loader.describe_models([str(a), str(b)])
    assert loader.VERSION in report
    line = [l for l in report.splitlines() if l.startswith("  Kandinsky-ImageSR-2.0 ->")]
    assert len(line) == 1 and str(a / "Kandinsky-ImageSR-2.0") in line[0] and str(b / "Kandinsky-ImageSR-2.0") in line[0]
