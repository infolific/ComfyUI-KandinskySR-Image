"""Kandinsky ImageSR 2.0 nodes: load the transformer; enhance images at 1x or upscale them x2 or x4 with a stock FLUX VAE."""
import os

import folder_paths
from comfy_api.latest import io

from . import loader, upscale

# "1x (enhance)" is the release's native-resolution enhancement: the output keeps the input's size
SCALES = {"1x (enhance)": 1, "2x": 2, "4x": 4}


class LoadKandinskyImageSRModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = [f for f in folder_paths.get_filename_list("diffusion_models") if os.path.basename(f).startswith("kandinsky_image_sr")]
        return io.Schema(
            node_id="KandinskyImageSRLoader",
            display_name="Load Kandinsky Image SR Model",
            category="Kandinsky SR",
            description="Loads the Kandinsky ImageSR 2.0 transformer (one model for 1x enhance, x2 and x4).",
            inputs=[io.Combo.Input("model", options=files, default=next((f for f in files if f.endswith("_bf16.safetensors")), files[0] if files else None),
                                   tooltip="models/diffusion_models (no subfolder needed): kandinsky_image_sr_2.0_bf16 (tools/convert_image_sr.py) or "
                                           "kandinsky_image_sr_2.0_int8_convrot (tools/convert_image_sr_int8.py: 4.8 GB, faster, close to bf16).")],
            outputs=[io.Custom("KANDINSKY_IMAGE_SR").Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        return io.NodeOutput(loader.load(folder_paths.get_full_path_or_raise("diffusion_models", model)))


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Kandinsky Image SR Upscale",
            category="Kandinsky SR",
            description="Enhances each image at its own resolution (1x) or super-resolves it x2 or x4, in one step, tile "
                        "by tile (1024 px output tiles, 25% overlap). Seedless: the same input gives the same output.",
            inputs=[
                io.Custom("KANDINSKY_IMAGE_SR").Input("model"),
                io.Vae.Input("vae", tooltip="The FLUX.1 VAE (ae.safetensors), the release's VAE."),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=list(SCALES), default="4x",
                               tooltip="1x (enhance): restore detail and clean up the image without changing its size. "
                                       "2x / 4x: upscale. 1x needs a model file converted from the x1 release "
                                       "(see the README)."),
                io.Int.Input("creativity", default=4, min=0, max=8,
                             tooltip="How much detail the model invents: 0 stays closest to the input, 8 adds the most. "
                                     "4 is the release default (1x: t 0.05, x2: t 0.15, x4: t 0.244). Use low levels at 1x "
                                     "to keep fine text and detail."),
                io.Int.Input("tile_batch_size", default=1, min=1, max=16, advanced=True,
                             tooltip="Tiles per transformer and VAE call. More tiles use more VRAM (the VAE needs most of it) and are not faster yet."),
                io.Combo.Input("kernels", options=["fast", "exact"], default="fast",
                               tooltip="fast: the transformer's norms, modulation, residual and RoPE in fused kernels (CUDA with "
                                       "Triton), the same arithmetic in another reduction order: as close to the reference as exact, "
                                       "faster. exact: the reference's ops, bit for bit."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, model, vae, image, scale, creativity, tile_batch_size, kernels) -> io.NodeOutput:
        return io.NodeOutput(upscale.upscale(model, vae, image, SCALES[scale], creativity, tile_batch_size, kernels))


NODES = [LoadKandinskyImageSRModel, KandinskyImageSRUpscale]
