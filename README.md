<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.png">
  <img src="assets/banner-light.png" alt="Kandinsky SR for ComfyUI: a face split by a vertical line, the source on the left and the x4 upscale on the right, with a loupe on the iris." width="100%">
</picture>

**ComfyUI-KandinskySR-Image** runs kandinskylab's Kandinsky ImageSR 2.0 natively in ComfyUI: enhance an image at
its own resolution, or upscale it x2 or x4. It is an image-only fork of
[PedroMarinhoDev/ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR), with every
video-specific node, model, kernel, tool and dependency removed, the release's 1x enhancement mode added, and the
release's model files loaded as they are downloaded, with no conversion step.

- **Enhance without upscaling.** `1x (enhance)` restores detail and cleans up an image and keeps its size.
- **The picture.** A small, soft source becomes a large, detailed one, and it stays the same picture: one step per
  tile.
- **Fast, and it fits.** Fused norm and decode kernels, int8 files; images run twice as fast as the reference.

`images 1x (enhance) · x2 · x4`

## Quick start

These steps assume **ComfyUI Portable for Windows** and an NVIDIA GPU. Run every command in a Command Prompt opened
in your `ComfyUI_windows_portable` folder (the one with `run_nvidia_gpu.bat`). There is nothing to `pip install`:
everything the nodes use ships with ComfyUI.

1. **Install the nodes.** With Git installed:

   ```bat
   git clone https://github.com/infolific/ComfyUI-KandinskySR-Image ComfyUI\custom_nodes\ComfyUI-KandinskySR-Image
   ```

   Without Git: on the GitHub page choose **Code > Download ZIP**, extract it into `ComfyUI\custom_nodes`, and
   rename the extracted folder to `ComfyUI-KandinskySR-Image`.

2. **Download the model**, unchanged from kandinskylab's release (about 9.5 GB). This uses the Hugging Face
   downloader that ComfyUI's embedded Python already includes:

   ```bat
   python_embeded\python.exe -c "from huggingface_hub import snapshot_download as d; d('kandinskylab/Kandinsky-ImageSR-2.0', allow_patterns=['model_index.json', 'transformer/*', 'vae/*'], local_dir=r'ComfyUI\models\diffusion_models\Kandinsky-ImageSR-2.0')"
   ```

   Or download the same files from [the model page](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main)
   in a browser and keep their layout: `model_index.json`, `transformer\` and `vae\` inside
   `ComfyUI\models\diffusion_models\Kandinsky-ImageSR-2.0\`.

3. **Start ComfyUI** (`run_nvidia_gpu.bat`; restart it if it was running) and open
   [`example_workflows/Kandinsky SR Image Enhance and Upscale.json`](example_workflows/Kandinsky%20SR%20Image%20Enhance%20and%20Upscale.json) (drag it onto the canvas,
   or find it in the template browser). Pick your picture in **Load Image**, choose **scale** (`1x (enhance)`, `2x`
   or `4x`) on the upscale node and run.

The release folder brings its own VAE, so there is no separate VAE to download or connect.

### Updating

Close ComfyUI, then from the `ComfyUI_windows_portable` folder run
`git -C ComfyUI\custom_nodes\ComfyUI-KandinskySR-Image pull` (or, without Git, delete the folder and extract a fresh
ZIP in its place). Start ComfyUI again. The console prints `Kandinsky SR Image <version> loaded` at startup, and the
loader node's title shows the same version, so you can see which copy is running.

### Smaller, faster: INT8 ConvRot (optional)

kandinskylab's [INT8 ConvRot release](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) is a
single file about half the size, close to BF16 in quality. Put it in its own folder with the BF16 release's small
`vae\` folder next to it:

```bat
python_embeded\python.exe -c "from huggingface_hub import snapshot_download as d; d('kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot', allow_patterns=['*.safetensors'], local_dir=r'ComfyUI\models\diffusion_models\Kandinsky-ImageSR-2.0-INT8-ConvRot')"
python_embeded\python.exe -c "from huggingface_hub import snapshot_download as d; d('kandinskylab/Kandinsky-ImageSR-2.0', allow_patterns=['vae/*'], local_dir=r'ComfyUI\models\diffusion_models\Kandinsky-ImageSR-2.0-INT8-ConvRot')"
```

Then pick its `.safetensors` file in **Load Kandinsky Image SR Model**. The
[W4A8 ConvRot release](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot) is set up the same
way.

If you already have the FLUX.1 VAE (`ae.safetensors` in `ComfyUI\models\vae`), you can skip the `vae/` download and connect
a **Load VAE** node to the upscale node's `vae` input instead.

Not on ComfyUI Portable? The steps are the same: clone into `ComfyUI/custom_nodes`, and run the same
`snapshot_download` commands with ComfyUI's Python from your ComfyUI folder, with `models/diffusion_models/...` as
`local_dir`.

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

At 1x, lower creativity keeps fine text and detail; higher levels add more texture. 1x needs a release that bakes
the x1 timesteps: the current BF16 release does (revision `44f95143` and newer). With an older download, 2x and 4x
work and 1x stops with a message that says so.

## Workflows

[`example_workflows/Kandinsky SR Image Enhance and Upscale.json`](example_workflows/Kandinsky%20SR%20Image%20Enhance%20and%20Upscale.json) does all three scales: pick
`1x (enhance)`, `2x` or `4x` in the upscale node's **scale** dropdown. It is set up for the BF16 release folder.

[`example_workflows/Kandinsky SR Image Enhance and Upscale (Advanced).json`](example_workflows/Kandinsky%20SR%20Image%20Enhance%20and%20Upscale%20%28Advanced%29.json)
is the same workflow on the advanced node, with **Load Image**'s mask connected: right-click the picture and open the mask
editor to paint the areas to protect.

## Nodes and inputs

Images run a one-step transformer on the FLUX.1 VAE, cut into overlapping 1024 px output tiles and blended back, as
a ComfyUI model on ComfyUI's own memory management, with no vendored runtime. Three nodes under **Kandinsky SR**:

- **Load Kandinsky Image SR Model:** lists the release folders and ConvRot files in `models/diffusion_models` and loads
  the one you pick as downloaded, with its VAE. Single files from the original ComfyUI-KandinskySR pack
  (`kandinsky_image_sr_2.0_*.safetensors`) still load too.
- **Kandinsky Image SR Upscale:** `vae` (optional; empty uses the model's own VAE), `scale` 1x (enhance), 2x or 4x, `creativity` 0-8 (how much detail the model
  invents; 4 is the release default), `kernels` fast or exact, `tile_batch_size` (advanced).

  **overlap** (advanced, default 0.25) sets how much neighbouring tiles share: more hides seams better but runs
  more tiles.

  There is no seed: the model takes one deterministic step with no noise, so the same image and settings always
  give the same result. The tile size is fixed at 1024 px by the release (the model is baked for it), so VRAM use
  does not depend on the image size.

- **Kandinsky Image SR Upscale (Advanced):** the same model and step, with controls for photo realism:

  | Input | What it does |
  |---|---|
  | `scale` | Adds `1x (strong enhance)`: shrinks the image by half and upscales it 2x, to rebuild soft or waxy texture at the same size. Small text and faces can change. |
  | `match_color` | Takes broad colour and tone from the source and keeps the model's fine detail (0 off, 1 full, the default). |
  | `detail_strength` | 1 keeps the model's result, below 1 blends it back towards the source, above 1 exaggerates it. |
  | `mask`, `masked_creativity`, `mask_feather` | A second creativity level where the mask is painted, for example 1 on faces and text. Only tiles that need both levels take a second pass. |
  | `overlap` | The minimum overlap. Tiles are spaced evenly, so the last row and column no longer take all the spare overlap. |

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
