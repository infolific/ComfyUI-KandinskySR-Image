<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.png">
  <img src="assets/banner-light.png" alt="Kandinsky SR for ComfyUI: a face split by a vertical line, the source on the left and the x4 upscale on the right, with a loupe on the iris." width="100%">
</picture>

**ComfyUI-KandinskySR-Image** runs kandinskylab's Kandinsky ImageSR 2.0 natively in ComfyUI: enhance an image at
its own resolution, or upscale it x2 or x4. It is an image-only fork of
[PedroMarinhoDev/ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR), with every
video-specific node, model, kernel, tool and dependency removed, and the release's 1x enhancement mode added.

- **Enhance without upscaling.** `1x (enhance)` restores detail and cleans up an image and keeps its size.
- **The picture.** A small, soft source becomes a large, detailed one, and it stays the same picture: one step per
  tile.
- **Fast, and it fits.** Fused norm and decode kernels, int8 files; images run twice as fast as the reference.

`images 1x (enhance) · x2 · x4`

## Images

In every comparison below, the source is enlarged with bicubic to the output size.

<img src="assets/cards/dress.webp" alt="A woman in a green sequin dress on a teal backdrop. Left: the whole upscale; right: the face, the source and Kandinsky SR." width="100%">

<sub>800x1200 → 3200x4800 (x4) · `kandinsky_image_sr_2.0_bf16`, creativity 4, `fast` · 15.1 s on an RTX 4090 · the square: the face, 285x380 output pixels, shown at 2x (1:1 at the column's width)</sub>

<img src="assets/cards/knit.webp" alt="A woman with wavy hair and wire glasses in a ribbed camel sweater, chin on hand. Left: the whole upscale; right: the sweater's stitches, the source and Kandinsky SR." width="100%">

<sub>1080x1480 → 4320x5920 (x4) · `kandinsky_image_sr_2.0_bf16`, creativity 4, `fast` · 29.6 s on an RTX 4090 · the square: the sweater's stitches, 273x380 output pixels, shown at 2x (1:1 at the column's width)</sub>

<img src="assets/cards/perfume.webp" alt="A perfume bottle lying on moss, its label reading Forest Essence, Elixir. Left: the whole upscale; right: the label's small print, the source and Kandinsky SR." width="100%">

<sub>1024x768 → 4096x3072 (x4) · `kandinsky_image_sr_2.0_bf16`, creativity 4, `fast` · 12.8 s on an RTX 4090 · the square: the label's small print, 416x200 output pixels, shown at 2x (1:1 at the column's width)</sub>

<img src="assets/cards/freckles.webp" alt="A close-up of a young woman's face, half in shadow, freckles and green eyes. Left: the whole upscale; right: the lower lashes and skin, the source and Kandinsky SR." width="100%">

<sub>896x1200 → 3584x4800 (x4) · `kandinsky_image_sr_2.0_bf16`, creativity 4, `fast` · 18.1 s on an RTX 4090 · the square: the lower lashes and skin, 270x380 output pixels, shown at 2x (1:1 at the column's width)</sub>

<p>
<a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/pool.jpg"><img src="assets/splits/pool.webp" alt="A young man with glasses lines up a pool shot under warm lamps. Left half: the source; right half: Kandinsky SR, the glasses." width="50.42%"></a><a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/cereal.jpg"><img src="assets/splits/cereal.webp" alt="A blue bowl of cornflakes with raspberries and blueberries, milk splashing, honey dripping from a dipper. Left half: the source; right half: Kandinsky SR, a raspberry among the flakes." width="49.47%"></a><br>
<a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/wall.jpg"><img src="assets/splits/wall.webp" alt="A man in a linen shirt leans on a sunlit plaster wall, holding a daisy. Left half: the source; right half: Kandinsky SR, the face." width="50.42%"></a><a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/penguin.jpg"><img src="assets/splits/penguin.webp" alt="A man in a parka and knit hat sits in the snow beside penguins. Left half: the source; right half: Kandinsky SR, a penguin's feathers." width="49.47%"></a><br>
<a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/painting.jpg"><img src="assets/splits/painting.webp" alt="An oil painting of a thawing town at sunset, a church spire, crows and snowdrops by a pool of meltwater. Left half: the source; right half: Kandinsky SR, the church spire." width="50.42%"></a><a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/field.jpg"><img src="assets/splits/field.webp" alt="A woman in a grey hanbok holds a bouquet in a field of wildflowers below a mountain. Left half: the source; right half: Kandinsky SR, the face." width="49.47%"></a><br>
<a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/sunset.jpg"><img src="assets/splits/sunset.webp" alt="A woman at a wooden railing at sunset with a folding bike and a ginger cat, a tower on the hill behind. Left half: the source; right half: Kandinsky SR, the cat's fur." width="50.42%"></a><a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/hiker.jpg"><img src="assets/splits/hiker.webp" alt="A smiling hiker with poles on a rocky ridge above green hills. Left half: the source; right half: Kandinsky SR, the plaid shirt." width="49.47%"></a><br>
<a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/map.jpg"><img src="assets/splits/map.webp" alt="A rider on a scooter above a 3D city map, tiny cars and the Statue of Liberty below. Left half: the source; right half: Kandinsky SR, the miniature cars." width="50.42%"></a><a href="https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/assets/showcase/mural.jpg"><img src="assets/splits/mural.webp" alt="Miniature figures painting a beach mural that reads No one can come close. Left half: the source; right half: Kandinsky SR, the lettering." width="49.47%"></a>
</p>

Each tile: one region at 1:1 output pixels (2x in the file), the source left of the line, Kandinsky SR right of it, the whole picture top right. Every picture here is the Image SR node's output at its defaults (`kandinsky_image_sr_2.0_bf16`, creativity 4, `fast`), untouched; 9-30 s each on an RTX 4090. The picture of the hiker, already 1887x1887, is x2; the rest x4. Click a tile for the full-size output (JPEG, quality 95).

## Enhance without upscaling (1x)

Set **scale** on **Kandinsky Image SR Upscale** to `1x (enhance)`. The output has the input's exact size. This is
the native-resolution enhancement (`upscale_factor=1`) of
[kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr), mirrored as it is there: the
same transformer and single step, with the input tiles fed to the VAE as they are (no bicubic resize) and the x1
creativity timesteps.

| Scale | Creativity 4 (default) `t` | Creativity 0-8 range |
|---:|---:|---:|
| 1x (enhance) | 0.05 | 0.005-0.118 |
| 2x | 0.15 | 0.07-0.30 |
| 4x | 0.244 | 0.17-0.38 |

At 1x, lower creativity keeps fine text and detail; higher levels add more texture. The 1x scale needs a
transformer file that bakes the x1 timesteps: convert the x1 release (revision `44f95143`) as shown under
[Model files](#model-files). With a file converted from an earlier release, 2x and 4x work and 1x stops with a
message that says so. [`example_workflows/kandinsky_image_enhance.json`](example_workflows/kandinsky_image_enhance.json)
is a ready 1x workflow.

## Install

- **git:** `git clone https://github.com/infolific/ComfyUI-KandinskySR-Image` in `ComfyUI/custom_nodes`.

There is nothing to `pip install`; restart ComfyUI afterwards. Do not install this pack next to the original
ComfyUI-KandinskySR: both register the same image node IDs.

## Model files

Images need one image transformer in `models/diffusion_models/` (any subfolder; the file name must start with
`kandinsky_image_sr`) and the FLUX.1 VAE (`ae.safetensors` in `models/vae/`, which most ComfyUI installs already
have).

**For 1x, 2x and 4x**, convert the x1 release of the weights (the tools need `torch` and `safetensors`):

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --include model_index.json --include 'transformer/*' --include 'vae/*' --local-dir ./imagesr-bf16
python tools/convert_image_sr.py ./imagesr-bf16 ComfyUI/models/diffusion_models/kandinsky-sr/kandinsky_image_sr_2.0_bf16.safetensors
# optional, smaller and faster:
python tools/convert_image_sr_int8.py ComfyUI/models/diffusion_models/kandinsky-sr/kandinsky_image_sr_2.0_bf16.safetensors
```

**For 2x and 4x only**, the upstream pack's ready-converted files work as they are:

| File | Size | Folder |
|---|---|---|
| [kandinsky_image_sr_2.0_bf16](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/blob/main/diffusion_models/kandinsky-sr/kandinsky_image_sr_2.0_bf16.safetensors) | 9.06 GB | `diffusion_models/kandinsky-sr/` |
| [kandinsky_image_sr_2.0_int8_convrot](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/blob/main/diffusion_models/kandinsky-sr/kandinsky_image_sr_2.0_int8_convrot.safetensors) | 5.14 GB | `diffusion_models/kandinsky-sr/` |
| [ae](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors) (FLUX.1 VAE) | 0.34 GB | `vae/` |

If one of these files does bake the x1 timesteps, 1x works with it too; the node checks the file and tells you.

## Workflows

[`example_workflows/`](example_workflows/) has an x4 upscale workflow and a 1x enhance workflow; they also show up
in ComfyUI's template browser. Point their Load Image node at your own file.

## Nodes and inputs

Images run a one-step transformer on the FLUX.1 VAE, cut into overlapping 1024 px output tiles and blended back, as
a ComfyUI model on ComfyUI's own memory management, with no vendored runtime. Two nodes under **Kandinsky SR**:

- **Load Kandinsky Image SR Model:** the image transformer (`bf16` or `int8_convrot`). The VAE is the stock FLUX.1
  VAE from ComfyUI's own **Load VAE** node.
- **Kandinsky Image SR Upscale:** `scale` 1x (enhance), 2x or 4x, `creativity` 0-8 (how much detail the model
  invents; 4 is the release default), `kernels` fast or exact, `tile_batch_size` (advanced).

## Speed

<img src="assets/cards/methods_image.webp" alt="The same detail from each image variant: exact bf16, fast bf16, exact int8, fast int8." width="100%">

<sub>The face close-up x4: the same region of the iris, 204x280 output pixels at 2x (1:1 at the column's width), one variant per column with its seconds and peak VRAM (the process's peak in nvidia-smi) on an RTX 4090 alone. PSNR against fast bf16: exact bf16 52.98 dB; exact int8 49.10 dB; fast int8 49.48 dB. Enlarged, the int8 panes differ from the default in a few pixels of the catchlights (at most 44 of 255).</sub>

Through the nodes on a warm ComfyUI server (0.44), on an RTX 4090, int8 file with `fast`. "Reference" is
kandinskylab's own code on the same card. These figures are the upstream pack's; 1x has not been timed here.

| | Reference | This pack | Peak VRAM |
|---|---|---|---|
| 1024x1024 x2 | 6.6 s | 3.4 s | 7.0 GB |
| 1024x1024 x4 | 18.3 s | 9.2 s | 7.2 GB |
| 640x424 x4 | 4.4 s | 2.3 s | 7.0 GB |

The bf16 image file takes about 40% longer and 12 GB. The fast kernels need an NVIDIA card (RTX 30 series or newer)
with Triton; without them the node runs the plain paths.

## License and credits

The nodes are under the GNU GPL v3 ([LICENSE](LICENSE)), like ComfyUI, whose code they import, and like the
original pack this is forked from. The model code follows kandinskylab's release, under the MIT License
([LICENSE-MIT](LICENSE-MIT)); [NOTICE](NOTICE) lists which files are adapted from where and what this fork changed.

- Original pack: [PedroMarinhoDev/ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR) (GPL-3.0)
- Kandinsky ImageSR: [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr),
  [weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT)
- FLUX.1 VAE: [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (Apache-2.0)

This project is not affiliated with kandinskylab or with PedroMarinhoDev.
