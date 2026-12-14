"""ComfyUI-KandinskySR-Image: Kandinsky ImageSR 2.0 as native ComfyUI nodes (image enhancement at 1x, upscaling at 2x and 4x)."""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .kandinsky_sr.image import loader as image_loader
from .kandinsky_sr.image import nodes as image_nodes

print(f"Kandinsky SR Image {image_loader.VERSION} loaded")


class KandinskySRImageExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [*image_nodes.NODES]


async def comfy_entrypoint() -> KandinskySRImageExtension:
    return KandinskySRImageExtension()
