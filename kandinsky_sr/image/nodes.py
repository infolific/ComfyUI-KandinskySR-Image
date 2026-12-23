"""Kandinsky ImageSR 2.0 nodes: load the release files; enhance images at 1x or upscale them x2 or x4."""
import folder_paths
from comfy_api.latest import io

from . import advanced, loader, upscale

# "1x (enhance)" is the release's native-resolution enhancement: the output keeps the input's size
SCALES = {"1x (enhance)": 1, "2x": 2, "4x": 4}
# the advanced node's scales: (model factor, shrink the input by half first)
ADVANCED_SCALES = {"1x (enhance)": (1, False), "1x (strong enhance)": (2, True), "2x": (2, False), "4x": (4, False)}


class LoadKandinskyImageSRModel(io.ComfyNode):
    _last_report = None

    @classmethod
    def define_schema(cls):
        roots = folder_paths.get_folder_paths("diffusion_models")
        models = loader.find_models(roots)
        report = loader.describe_models(roots)
        if report != cls._last_report:  # once at startup, then whenever the list changes
            cls._last_report = report
            print(report)
        return io.Schema(
            node_id="KandinskyImageSRLoader",
            display_name=f"Load Kandinsky Image SR Model (v{loader.VERSION})",
            category="Kandinsky SR",
            description="Loads Kandinsky ImageSR 2.0 from kandinskylab's release files, as downloaded (one model for 1x "
                        "enhance, x2 and x4).",
            inputs=[io.Combo.Input("model", options=models, default=models[0] if models else None,
                                   tooltip="From models/diffusion_models: the BF16 release folder (Kandinsky-ImageSR-2.0, "
                                           "with model_index.json, transformer/ and vae/), or the INT8 / W4A8 ConvRot "
                                           "release .safetensors file (with the release's vae/ folder next to it). "
                                           "Both bring their VAE.")],
            outputs=[io.Custom("KANDINSKY_IMAGE_SR").Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        return io.NodeOutput(loader.load(loader.resolve(model, folder_paths.get_folder_paths("diffusion_models"))))


def _resolve_vae(model, vae):
    vae = vae if vae is not None else model.vae
    if vae is None:
        raise ValueError("No VAE: put the release's vae/ folder next to the model file, or connect a Load VAE node "
                         "with the FLUX.1 VAE (ae.safetensors).")
    return vae


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Kandinsky Image SR Upscale",
            category="Kandinsky SR",
            description="Enhances each image at its own resolution (1x) or super-resolves it x2 or x4, in one step, tile "
                        "by tile (1024 px output tiles). There is no seed: the model "
                        "adds no noise, so the same input and settings always give the same output.",
            inputs=[
                io.Custom("KANDINSKY_IMAGE_SR").Input("model"),
                io.Vae.Input("vae", optional=True,
                             tooltip="Optional: leave empty to use the VAE that came with the model (the release's vae/ folder). "
                                     "Or connect the FLUX.1 VAE (ae.safetensors) from Load VAE."),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=list(SCALES), default="4x",
                               tooltip="1x (enhance): restore detail and clean up the image without changing its size. "
                                       "2x / 4x: upscale."),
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
                io.Float.Input("overlap", default=0.25, min=0.0, max=0.75, step=0.05, advanced=True,
                               tooltip="How much neighbouring tiles overlap (0.25 is the release default). More overlap "
                                       "blends seams more smoothly but processes more tiles (slower); less is faster. "
                                       "VRAM use does not change: the tile size is fixed at 1024 px by the model."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, model, image, scale, creativity, tile_batch_size, kernels, overlap=0.25, vae=None) -> io.NodeOutput:
        vae = _resolve_vae(model, vae)
        return io.NodeOutput(upscale.upscale(model, vae, image, SCALES[scale], creativity, tile_batch_size, kernels, overlap))


class KandinskyImageSRUpscaleAdvanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSRUpscaleAdvanced",
            display_name="Kandinsky Image SR Upscale (Advanced)",
            category="Kandinsky SR",
            description="Kandinsky Image SR Upscale with controls for photo realism: colour matched to the source, a strong "
                        "1x enhance, a second creativity level under a mask, a detail strength, and evenly spaced tiles.",
            inputs=[
                io.Custom("KANDINSKY_IMAGE_SR").Input("model"),
                io.Vae.Input("vae", optional=True,
                             tooltip="Optional: leave empty to use the VAE that came with the model. Or connect the FLUX.1 "
                                     "VAE (ae.safetensors) from Load VAE."),
                io.Image.Input("image"),
                io.Mask.Input("mask", optional=True,
                              tooltip="Optional: where the mask is white (painted), masked_creativity is used instead of "
                                      "creativity. Paint faces and text to protect them. An empty mask changes nothing."),
                io.Combo.Input("scale", options=list(ADVANCED_SCALES), default="4x",
                               tooltip="1x (enhance): restore detail at the same size. 1x (strong enhance): shrink the image by "
                                       "half and upscale it 2x, so the model rebuilds soft or waxy texture; same size, but "
                                       "small text and faces can change. 2x / 4x: upscale."),
                io.Int.Input("creativity", default=4, min=0, max=8,
                             tooltip="How much detail the model invents: 0 stays closest to the input, 8 adds the most."),
                io.Int.Input("masked_creativity", default=1, min=0, max=8,
                             tooltip="The creativity inside the mask. Used only when a mask is connected and painted. Tiles "
                                     "that need both levels run the transformer and the VAE decode twice."),
                io.Int.Input("mask_feather", default=16, min=0, max=256,
                             tooltip="Softens the mask's edge, in input image pixels, so the two creativity levels blend."),
                io.Float.Input("match_color", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Takes broad colour and tone from the source and keeps the model's fine detail. "
                                       "0: off. 1: full match."),
                io.Float.Input("detail_strength", default=1.0, min=0.0, max=1.5, step=0.05,
                               tooltip="How much of the added detail to keep. 1: the model's result. Below 1: blended back "
                                       "towards the source, for a more natural look. Above 1: exaggerated."),
                io.Int.Input("tile_batch_size", default=1, min=1, max=16, advanced=True,
                             tooltip="Tiles per transformer and VAE call. More tiles use more VRAM and are not faster yet."),
                io.Combo.Input("kernels", options=["fast", "exact"], default="fast", advanced=True,
                               tooltip="fast: fused kernels (CUDA with Triton). exact: the reference's ops."),
                io.Float.Input("overlap", default=0.25, min=0.05, max=0.75, step=0.05, advanced=True,
                               tooltip="The least that neighbouring tiles overlap. Tiles are spaced evenly, so the overlap is "
                                       "often larger, at no extra cost."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, model, image, scale, creativity, masked_creativity, mask_feather, match_color, detail_strength,
                tile_batch_size, kernels, overlap=0.25, vae=None, mask=None) -> io.NodeOutput:
        factor, shrink = ADVANCED_SCALES[scale]
        return io.NodeOutput(advanced.upscale(
            model, _resolve_vae(model, vae), image, factor, creativity, shrink=shrink, mask=mask,
            masked_creativity=masked_creativity, mask_feather=mask_feather, match_color=match_color,
            detail_strength=detail_strength, tile_batch=tile_batch_size, kernels=kernels, overlap=overlap))


NODES = [LoadKandinskyImageSRModel, KandinskyImageSRUpscale, KandinskyImageSRUpscaleAdvanced]
