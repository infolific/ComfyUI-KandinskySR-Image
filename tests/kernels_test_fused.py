"""Fused kernels: availability on the CPU; on a GPU (KSR_TEST_GPU=1) the fused elementwise kernels against the unfused
ops, on small shapes."""
import os

import pytest
import torch
import torch.nn.functional as F

from ksr_pack.kandinsky_sr.kernels import fused

gpu = pytest.mark.skipif(os.environ.get("KSR_TEST_GPU") != "1" or not torch.cuda.is_available(), reason="needs KSR_TEST_GPU=1")


def test_unavailable_on_cpu():
    assert not fused.available("cpu")


@gpu
def test_fused_match_unfused():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 200, 320, generator=g).cuda()
    shift, scale, gate = (torch.randn(2, 1, 320, generator=g).cuda() for _ in range(3))
    o = torch.randn(2, 200, 320, generator=g).cuda().to(torch.bfloat16)
    ref = (F.layer_norm(x, (320,)) * (scale + 1) + shift).to(torch.bfloat16)
    assert (fused.adaln(x, shift, scale, torch.bfloat16) != ref).float().mean() < 1e-3
    nx, normed = fused.residual_adaln(x, gate, o, shift, scale, torch.bfloat16)
    assert torch.equal(nx, x + gate * o.float())
    assert (normed != (F.layer_norm(nx, (320,)) * (scale + 1) + shift).to(torch.bfloat16)).float().mean() < 1e-3
    q = torch.randn(1, 50, 3, 64, generator=g).cuda().to(torch.bfloat16)
    w = torch.rand(64, generator=g).cuda() + 0.5
    ang = torch.rand(1, 50, 1, 32, generator=g).cuda() * 10
    freqs = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1).view(1, 50, 1, 32, 2, 2)
    normed = F.rms_norm(q.float(), (64,), w, 1e-6).to(torch.bfloat16)
    ref = (freqs * normed.float().unflatten(-1, (-1, 1, 2))).sum(-1).flatten(-2).to(torch.bfloat16)
    assert (fused.rms_rope(q, w, freqs, 1e-6) != ref).float().mean() < 1e-3
