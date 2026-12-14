"""Load Kandinsky ImageSR 2.0 from kandinskylab's release files as they are downloaded, with no conversion:

- the BF16 release folder (huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0): model_index.json, transformer/ (config
  and safetensors shards) and vae/ (the FLUX.1 VAE in Diffusers layout, which ComfyUI converts on load);
- an INT8 or W4A8 ConvRot release file (kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot, -W4A8-ConvRot): one safetensors
  file whose quantized layers carry ComfyUI's per-layer `comfy_quant` markers, read by ComfyUI's mixed-precision ops,
  and whose metadata holds the transformer config. A vae/ folder from the BF16 release next to the file supplies the VAE;
- a single file from the original ComfyUI-KandinskySR pack (kandinsky_image_sr_2.0_*.safetensors), for compatibility.

Every tensor keeps the release's name. As the reference loads them, the per-timestep tables and the modulation stay
float32 and the rest runs in bf16.
"""
import json
import logging
import os

import torch
from safetensors import safe_open

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils

from .model import KandinskyImageSR

log = logging.getLogger("KandinskySR")

VERSION = "1.4.0"  # keep in step with pyproject.toml; shown in the loader node and in its errors

ARCH_KEYS = ("in_visual_dim", "out_visual_dim", "time_dim", "patch_size", "model_dim", "ff_dim", "num_visual_blocks",
             "axes_dims", "visual_cond", "baked_latent_size")
FP32_KEYS = ("time_embed_table", "xattn_bias_table")
CONVROT_CONFIG_KEY = "kandinsky-imagesr.transformer_config"  # kandinsky_image_sr/quantization.py GGUF_CONFIG
# the release pipeline's settings, for files that carry only the transformer config
RELEASE_DEFAULTS = {"default_timesteps": {1: 0.05, 2: 0.15, 4: 0.244}, "overlap": 0.25, "vae_scaling_factor": 0.3611}
X1_TIMESTEPS = (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118)


class _OpsConfig:
    def __init__(self, quant_config):
        self.quant_config = quant_config


class ImageSR:
    """The loaded transformer in its patcher, the release's pipeline settings and, for a release folder, its VAE."""

    def __init__(self, patcher, settings, vae=None):
        self.patcher = patcher
        self.vae = vae
        self.baked_timesteps = [float(t) for t in settings["baked_timesteps"]]
        self.default_timesteps = {int(k): float(v) for k, v in settings["default_timesteps"].items()}
        self.upscale_factors = tuple(int(f) for f in settings["upscale_factors"])
        self.tile_size = int(settings["tile_size"])
        self.overlap = float(settings["overlap"])
        self.scaling_factor = float(settings["vae_scaling_factor"])

    def supports(self, factor):
        return factor in self.upscale_factors

    def has_timestep(self, timestep):
        return any(abs(t - timestep) <= 1e-6 for t in self.baked_timesteps)

    def timestep_index(self, timestep):
        for i, t in enumerate(self.baked_timesteps):
            if abs(t - timestep) <= 1e-6:
                return i
        raise ValueError(f"timestep {timestep} is not baked into this model; available: {self.baked_timesteps}")


# ---------------------------------------------------------------------------------------------------------------------
# finding the models


def is_release_folder(path):
    return os.path.isfile(os.path.join(path, "model_index.json")) and os.path.isfile(os.path.join(path, "transformer", "config.json"))


def find_models(roots):
    """Release folders and single model files under the diffusion_models folders, as paths relative to their root.
    A folder is listed when it holds model_index.json and transformer/config.json; a .safetensors file when its path
    names Kandinsky and it is not part of a release (a transformer/ shard or a vae/ file). Each name is listed once:
    ComfyUI can list the same folder under several roots (models/unet and models/diffusion_models, extra model paths),
    and resolve() loads the first root that has the name."""
    found = []
    for root in dict.fromkeys(os.path.normcase(os.path.realpath(r)) for r in roots):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            rel = os.path.relpath(dirpath, root)
            parts = [] if rel == "." else rel.split(os.sep)
            if len(parts) >= 3:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in ("transformer", "vae")]  # release parts, never models
            if is_release_folder(dirpath):
                found.append("/".join(parts))
            for f in filenames:
                path = "/".join(parts + [f])
                if f.endswith(".safetensors") and "kandinsky" in path.lower():
                    found.append(path)
    # one entry per name; on Windows names that differ only in case are the same folder
    found = list({os.path.normcase(p): p for p in reversed(found)}.values())[::-1]
    folders = sorted(p for p in found if not p.endswith(".safetensors"))
    return folders + sorted(p for p in found if p.endswith(".safetensors"))


def describe_models(roots):
    """The model list as ComfyUI's console shows it: the folders searched, then each entry with every full path it is
    found at (the first one is the one that loads)."""
    lines = ["Kandinsky SR Image %s: searching %s" % (VERSION, "; ".join(roots) or "(no diffusion_models folders)")]
    for name in find_models(roots):
        paths = [os.path.join(r, name) for r in roots if os.path.exists(os.path.join(r, name))]
        lines.append("  %s -> %s" % (name, " | ".join(paths)))
    return "\n".join(lines)


def resolve(name, roots):
    for root in roots:
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} is not in models/diffusion_models")


# ---------------------------------------------------------------------------------------------------------------------
# reading the release formats


def _settings_from_config(config, pipeline=None, vae_config=None):
    pipeline = pipeline or {}
    baked = [float(t) for t in config["baked_timesteps"]]
    factors = pipeline.get("upscale_factors")
    if factors is None:  # x1 is served when its calibrated timesteps are baked
        factors = ([1] if all(any(abs(t - b) <= 1e-6 for b in baked) for t in X1_TIMESTEPS) else []) + [2, 4]
    defaults = pipeline.get("one_step_t_by_factor") or RELEASE_DEFAULTS["default_timesteps"]
    return {
        "architecture": {**{k: config[k] for k in ARCH_KEYS},
                         "baked_visual_modulation": bool(config.get("baked_visual_modulation", False))},
        "baked_timesteps": baked,
        "default_timesteps": defaults,
        "upscale_factors": factors,
        "tile_size": pipeline.get("tile_size", int(config["baked_latent_size"]) * 8),
        "overlap": pipeline.get("overlap", RELEASE_DEFAULTS["overlap"]),
        "vae_scaling_factor": (vae_config or {}).get("scaling_factor", RELEASE_DEFAULTS["vae_scaling_factor"]),
    }


def _read_json(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


def read_release_folder(path):
    """The transformer's tensors (the shards joined, bf16 but for the float32 tables) and the settings."""
    tdir = os.path.join(path, "transformer")
    config = _read_json(tdir, "config.json")
    vae_config_path = os.path.join(path, "vae", "config.json")
    vae_config = _read_json(vae_config_path) if os.path.isfile(vae_config_path) else None
    settings = _settings_from_config(config, _read_json(path, "model_index.json"), vae_config)
    index = os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")
    shards = sorted(set(_read_json(index)["weight_map"].values())) if os.path.isfile(index) else ["diffusion_pytorch_model.safetensors"]
    state_dict = {}
    for shard in shards:
        for key, t in comfy.utils.load_torch_file(os.path.join(tdir, shard), safe_load=True).items():
            state_dict[key] = t.float() if key.endswith(FP32_KEYS) else t.to(torch.bfloat16)
    return state_dict, settings


def read_file(path):
    """A ConvRot release file or a file of the original pack: its tensors and settings."""
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    if CONVROT_CONFIG_KEY in metadata:
        state_dict = comfy.utils.load_torch_file(path, safe_load=True)
        for key in [k for k in state_dict if k.endswith(".comfy_quant")]:
            scale_key = key[: -len("comfy_quant")] + "weight_scale"
            scale = state_dict.get(scale_key)
            if scale is not None and scale.ndim == 1:  # one scale per output row: ComfyUI's int8 layout wants [N, 1]
                state_dict[scale_key] = scale.reshape(-1, 1)
        return state_dict, _settings_from_config(json.loads(metadata[CONVROT_CONFIG_KEY]))
    if metadata.get("model") == "kandinsky_image_sr_2.0":
        return comfy.utils.load_torch_file(path, safe_load=True), json_settings(metadata)
    raise ValueError(f"{os.path.basename(path)} is not a Kandinsky ImageSR 2.0 release file (a ConvRot safetensors file) "
                     "or a release folder")


def load_release_vae(path):
    """The release folder's FLUX.1 VAE (vae/, Diffusers layout) as a ComfyUI VAE, or None when the folder has none."""
    vdir = os.path.join(path, "vae")
    for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"):
        file = os.path.join(vdir, name)
        if os.path.isfile(file):
            sd, metadata = comfy.utils.load_torch_file(file, return_metadata=True)
            vae = comfy.sd.VAE(sd=sd, metadata=metadata)
            vae.throw_exception_if_invalid()
            return vae
    return None


# ---------------------------------------------------------------------------------------------------------------------


def build(state_dict, settings, dtype=torch.bfloat16, vae=None, name="model"):
    """The transformer from release tensors and settings, in a ComfyUI patcher."""
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    arch = dict(settings["architecture"])
    # the weights decide the block layout: the current release bakes each block's modulation into a table
    arch["baked_visual_modulation"] = any(k.endswith(".visual_modulation_table") for k in state_dict)
    if arch.pop("visual_cond"):
        raise ValueError("visual_cond checkpoints are not supported")
    arch.pop("baked_latent_size")

    # the norms run in float32 over bf16 weights, so the ops cast per call
    operations = comfy.ops.manual_cast
    quant_config = comfy.utils.detect_layer_quantization(state_dict, "")
    if quant_config is not None:
        operations = comfy.ops.pick_operations(dtype, dtype, load_device=load_device, model_config=_OpsConfig(quant_config))
    model = KandinskyImageSR(**arch, num_timesteps=len(settings["baked_timesteps"]),
                             device=offload_device, dtype=dtype, operations=operations)
    comfy.model_management.archive_model_dtypes(model)
    # attribute access on purpose: main.py rebinds CoreModelPatcher to the dynamic patcher after imports
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    size = sum(t.numel() * t.element_size() for t in state_dict.values()) / 2**30
    try:
        model.load_state_dict(state_dict, strict=True, assign=patcher.is_dynamic())
    except RuntimeError as error:
        raise RuntimeError(f"Kandinsky SR Image {VERSION}: {name} does not match the model layout. {error}") from error
    log.info("Kandinsky ImageSR: loaded %s (%.1f GB)", name, size)
    return ImageSR(patcher, settings, vae)


def load(path, dtype=torch.bfloat16, state_dict=None, metadata=None):
    """path: a release folder or a single release file. state_dict/metadata: load other weights into the same model
    (the parity tests use the original float32 modulation this way; metadata in the original pack's format)."""
    if state_dict is not None:
        return build(state_dict, json_settings(metadata), dtype, name=os.path.basename(path))
    if os.path.isdir(path):
        if not is_release_folder(path):
            raise ValueError(f"{path} is not a Kandinsky ImageSR release folder (model_index.json and transformer/)")
        state_dict, settings = read_release_folder(path)
        return build(state_dict, settings, dtype, vae=load_release_vae(path), name=os.path.basename(path.rstrip("/\\")))
    state_dict, settings = read_file(path)
    # a ConvRot file may sit next to the release's vae/ folder: it then brings its VAE like the release folder
    folder = os.path.dirname(path)
    vae_config = os.path.join(folder, "vae", "config.json")
    if os.path.isfile(vae_config):
        settings["vae_scaling_factor"] = _read_json(vae_config).get("scaling_factor", settings["vae_scaling_factor"])
    return build(state_dict, settings, dtype, vae=load_release_vae(folder), name=os.path.basename(path))


def json_settings(metadata):
    """The settings stored in a file of the original pack (the metadata of its tools/convert_image_sr.py)."""
    return {
        "architecture": json.loads(metadata["architecture"]),
        "baked_timesteps": json.loads(metadata["baked_timesteps"]),
        "default_timesteps": json.loads(metadata["default_timesteps"]),
        "upscale_factors": json.loads(metadata.get("upscale_factors", "[2, 4]")),
        "tile_size": metadata["tile_size"],
        "overlap": metadata["overlap"],
        "vae_scaling_factor": metadata["vae_scaling_factor"],
    }
