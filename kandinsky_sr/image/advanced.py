"""The advanced image node's pipeline: upscale.py's tiles and single step, plus controls for photo realism.

- tiles are spaced evenly: the same number of tiles as upscale.py, with the spare overlap shared between them all;
- match_color: broad colour and tone from the source, fine detail from the model (the release's Flash correction);
- shrink ("1x strong enhance"): the input is halved and upscaled x2, so the model rebuilds the finest texture;
- mask: a second creativity level where the mask is set; only tiles that need both levels run twice;
- detail_strength: the result blended with, or pushed away from, the source.

The corrections run per tile, before the blend, so their memory does not grow with the image."""
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

from . import upscale as base


def even_positions(length, tile, stride):
    """As many tiles as base.tile_positions, at even spacing (never more than stride apart)."""
    count = len(base.tile_positions(length, tile, stride))
    if count == 1:
        return [0]
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def match_low_frequencies(pixels, source, strength=1.0):
    """pixels with the low frequencies of source, both [B, 3, H, W]. As the reference's fast.wavelet: the five levels of
    the undecimated binomial filter telescope to one low-pass of the difference."""
    kernel = pixels.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = source - pixels
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), kernel, dilation=r, groups=3)
    return pixels + strength * delta


def prepare_mask(mask, height, width, feather, device):
    """MASK [H', W'] -> [1, 1, height, width] in [0, 1] on the device, its edge softened over about feather pixels."""
    mask = mask[None, None].to(device).float().clamp(0.0, 1.0)
    if mask.shape[-2:] != (height, width):
        mask = F.interpolate(mask, size=(height, width), mode="bilinear", align_corners=False)
    if feather > 0 and mask.min() < mask.max():
        x = torch.arange(-feather, feather + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / (feather / 2.0)) ** 2)
        kernel = kernel / kernel.sum()
        mask = F.conv2d(F.pad(mask, (feather, feather, 0, 0), mode="replicate"), kernel[None, None, None, :])
        mask = F.conv2d(F.pad(mask, (0, 0, feather, feather), mode="replicate"), kernel[None, None, :, None])
        # rounding in the kernel's sum must not leave a "nearly 1" interior that would cost a second pass
        mask = torch.where(mask > 0.999, 1.0, torch.where(mask < 0.001, 0.0, mask))
    return mask


def _pad_to(x, height, width):
    pad_h, pad_w = height - x.shape[-2], width - x.shape[-1]
    return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else x


def _restore(model, vae, lq, mask, timestep, masked_timestep, fast):
    """Restored tiles at timestep, at masked_timestep where the mask [B, 1, tile, tile] is 1, and mixed in between."""
    if mask is None:
        return base.restore_tiles(model, vae, lq, timestep, fast)
    inside = [i for i in range(len(lq)) if mask[i].max() > 0]
    outside = [i for i in range(len(lq)) if mask[i].min() < 1]
    out = 0.0
    for tiles, t, weight in ((outside, timestep, 1.0 - mask), (inside, masked_timestep, mask)):
        if tiles:
            part = torch.zeros((len(lq), 3, *mask.shape[-2:]), device=lq.device)
            part[tiles] = base.restore_tiles(model, vae, lq[tiles], t, fast).float()
            out = out + part * weight
    return out


def upscale_image(model, vae, image, factor, timestep, *, shrink=False, mask=None, masked_timestep=None, mask_feather=16,
                  match_color=1.0, detail_strength=1.0, tile_batch=1, progress=None, kernels="exact", overlap=0.25):
    """image: [H, W, 3] float in [0, 1]. Returns [H * scale, W * scale, 3] float32 on the CPU, where scale is factor, or
    factor / 2 with shrink. mask: [H', W'], 1 where masked_timestep replaces timestep."""
    device = model.patcher.load_device
    fast = kernels == "fast" and base._fast_available(device)
    tile_size = model.tile_size
    lq_tile = tile_size // factor
    height, width = image.shape[:2]

    pixels = image[..., :3].movedim(-1, 0).unsqueeze(0).float().clamp(0.0, 1.0).contiguous().cpu()
    source = None  # the untouched input at the output's size, where the model sees a smaller one
    if shrink:
        source = _pad_to(pixels, height + height % 2, width + width % 2)  # even sides: the halves line up exactly
        pixels = F.interpolate(source, size=(source.shape[-2] // 2, source.shape[-1] // 2), mode="bicubic",
                               align_corners=False, antialias=True).clamp(0.0, 1.0)
    out_scale = factor // 2 if shrink else factor
    pixels = _pad_to(pixels, max(pixels.shape[-2], lq_tile), max(pixels.shape[-1], lq_tile))
    lq_h, lq_w = pixels.shape[-2:]
    out_h, out_w = lq_h * factor, lq_w * factor
    if shrink:
        source = _pad_to(source, out_h, out_w)

    if mask is not None and masked_timestep is not None and masked_timestep != timestep:
        mask = prepare_mask(mask, height, width, mask_feather, device)
        # the mask on the grid of the model's input: at half size with shrink, and padded like the image
        if shrink:
            mask = F.interpolate(mask, size=((height + 1) // 2, (width + 1) // 2), mode="bilinear", align_corners=False)
        mask = _pad_to(mask, lq_h, lq_w) if mask.max() > 0 else None
    else:
        mask = None

    stride = max(1, int(lq_tile * (1.0 - overlap)))
    tops, lefts = even_positions(lq_h, lq_tile, stride), even_positions(lq_w, lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]
    accumulator = torch.zeros(1, 3, out_h, out_w, device=device)
    weights = torch.zeros(1, 1, out_h, out_w, device=device)
    base.load_models(model, vae, tile_batch)

    def crop(x, r, c, scale=1):
        top, left, side = tops[r] * scale, lefts[c] * scale, lq_tile * scale
        return x[:, :, top:top + side, left:left + side]

    def resize(x, mode):
        return x if factor == 1 else F.interpolate(x, size=(tile_size, tile_size), mode=mode, align_corners=False)

    for start in range(0, len(cells), tile_batch):
        comfy.model_management.throw_exception_if_processing_interrupted()
        chunk = cells[start:start + tile_batch]
        tiles = torch.cat([resize(crop(pixels, r, c), "bicubic") for r, c in chunk]).clamp(0.0, 1.0)
        tile_mask = None if mask is None else torch.cat([resize(crop(mask, r, c), "bilinear") for r, c in chunk])
        restored = _restore(model, vae, base.encode_tiles(model, vae, tiles, fast), tile_mask, timestep, masked_timestep, fast)

        if match_color > 0 or detail_strength != 1:
            origin = tiles if source is None else torch.cat([crop(source, r, c, factor) for r, c in chunk])
            origin = origin.to(device)
            if match_color > 0:
                restored = match_low_frequencies(restored, origin, match_color)
            if detail_strength != 1:
                restored = torch.lerp(origin, restored, detail_strength)
            restored = restored.clamp(0.0, 1.0)

        for i, (r, c) in enumerate(chunk):
            w = base.window(tile_size, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1, device)[None, None]
            crop(accumulator, r, c, factor).add_(restored[i:i + 1] * w)
            crop(weights, r, c, factor).add_(w)
        if progress is not None:
            progress.update(len(chunk))

    out = accumulator.div_(weights.clamp_min_(1e-6))[:, :, :height * out_scale, :width * out_scale]
    return out[0].movedim(0, -1).cpu()


def upscale(model, vae, images, factor, creativity=4, *, shrink=False, mask=None, masked_creativity=1, tile_batch=1,
            overlap=0.25, **options):
    """images: IMAGE [B, H, W, 3]. mask: MASK [B or 1, H, W] or None. The other options are upscale_image's."""
    if not 0.0 < overlap < 1.0:
        raise ValueError(f"overlap must lie in (0, 1), got {overlap}")
    timestep = base.creativity_timestep(model, factor, creativity)
    masked_timestep = None
    if mask is not None:
        masked_timestep = base.creativity_timestep(model, factor, masked_creativity)
        mask = mask[None] if mask.ndim == 2 else mask
        if len(mask) not in (1, len(images)):
            raise ValueError(f"{len(mask)} masks for {len(images)} images: connect one mask, or one per image")
    height, width = ((n + 1) // 2 if shrink else n for n in images.shape[1:3])
    _, tops, lefts = base.tile_grid(height, width, factor, model.tile_size, overlap)
    progress = comfy.utils.ProgressBar(len(images) * len(tops) * len(lefts))
    return torch.stack([
        upscale_image(model, vae, image, factor, timestep, shrink=shrink,
                      mask=None if mask is None else mask[i % len(mask)], masked_timestep=masked_timestep,
                      tile_batch=tile_batch, progress=progress, overlap=overlap, **options)
        for i, image in enumerate(images)])
