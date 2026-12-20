# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only tiled scaling, causal convolution and simulated OOM checks."""
import importlib.util
from pathlib import Path
import sys
from unittest import mock
import weakref

import torch


def load(root, name):
    spec = importlib.util.spec_from_file_location("comfy.probe_" + name, root / "comfy" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_tiles(before, after):
    cases = 0
    for shape in [(13,), (9, 13), (5, 9, 13)]:
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            x = torch.randn(2, 3, *shape).to(dtype)
            for overlap in (0, 1, 2, 4):
                for scale in (1, 2):
                    def decode(tile):
                        y = tile + tile.flatten()[0]
                        for axis in range(2, y.ndim):
                            y = y.repeat_interleave(scale, dim=axis)
                        return y

                    args = dict(tile=(6,) * len(shape), overlap=overlap, upscale_amount=scale)
                    expected = before(x, decode, **args)
                    actual = after(x, decode, **args)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    cases += 1

    # A final decoder tile extends beyond the image. Feather before clipping.
    axis = torch.arange(8.)
    x = (axis[:, None] + axis).reshape(1, 1, 8, 8)
    out = after(x, lambda t: t[:, :, :1, :1].expand(1, 1, 7, 7),
                tile=(6, 6), overlap=4, upscale_amount=1, out_channels=1)
    a = torch.tensor([0, 0, .5, 2/3, 1, 4/3, 1.5, 2])
    torch.testing.assert_close(out[0, 0], a[:, None] + a)

    previous = None

    def video(tile):
        nonlocal previous
        assert previous is None or previous() is None
        y = tile.repeat_interleave(4, dim=2)[:, :, 3:].clone()
        previous = weakref.ref(y)
        return y

    x = torch.randn(2, 3, 5, 5, 7)
    with mock.patch.object(torch, "zeros_like", wraps=torch.zeros_like) as zeros:
        out = after(x, video, tile=(3, 4, 4), overlap=(1, 2, 2),
                    upscale_amount=(lambda t: 4*t-3, 1, 1), index_formulas=(4, 1, 1))
        assert [c.args[0].shape[1] for c in zeros.call_args_list] == [1, 1]
    torch.testing.assert_close(out, video(x))
    return cases


def check_conv(ops):
    for frames, pad, mode, causal in [(1, 0, "zeros", True), (3, 0, "zeros", True),
                                      (1, 1, "zeros", True), (1, 0, "replicate", True),
                                      (3, 0, "zeros", False)]:
        for groups in (1, 2):
            for bias in (None, torch.randn(4)):
                layer = ops.disable_weight_init.Conv3d(4, 4, 3, stride=(1, 2, 1),
                    padding=(pad, 1, 2), dilation=(1, 1, 2), groups=groups, padding_mode=mode)
                x = torch.randn(2, 4, frames, 9, 11)
                w = torch.randn_like(layer.weight)
                expected = torch.nn.Conv3d._conv_forward(layer, x, w[:, :, -frames:] if causal else w, bias)
                with mock.patch.object(torch.nn.functional, "conv2d", wraps=torch.nn.functional.conv2d) as spy:
                    actual = layer._conv_forward(x, w, bias, autopad="causal_zero" if causal else None)
                    assert spy.called == (frames == 1 and not pad and mode == "zeros" and causal)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def check_retry(sd):
    for ratio, size in [(4, 64), (8, 64), (16, 32), (32, 16)]:
        vae = sd.VAE.__new__(sd.VAE)
        vae.process_output = lambda x: x
        vae.first_stage_model = mock.Mock()
        vae.first_stage_model.decode.side_effect = sd.model_management.OOM_EXCEPTION("synthetic")
        vae.patcher = mock.Mock(**{"get_free_memory.return_value": 1})
        vae.memory_used_decode = lambda shape, dtype: 1
        vae.device = vae.output_device = torch.device("cpu")
        vae.vae_dtype, vae.upscale_ratio = torch.float32, ratio
        vae.latent_dim, vae.extra_1d_channel, vae.disable_offload = 2, None, False
        vae.decode_tiled_ = mock.Mock(return_value=torch.zeros(1, 3, 8, 8))
        with mock.patch.object(sd.model_management, "load_models_gpu"):
            vae.decode(torch.zeros(1, 4, 8, 8))
        vae.decode_tiled_.assert_called_once_with(mock.ANY, tile_x=size, tile_y=size, overlap=size//4)


if __name__ == "__main__":
    runtime, original, candidate = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime.resolve()))
    sys.argv[1:] = ["--cpu", "--disable-api-nodes"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd
    torch.set_num_threads(1)
    torch.manual_seed(803)
    cases = check_tiles(load(original, "utils").tiled_scale_multidim, load(candidate, "utils").tiled_scale_multidim)
    check_conv(load(candidate, "ops"))
    check_retry(load(candidate, "sd"))
    print(f"{cases} exact tile comparisons, clipping, video lifetime, 20 convolution and 4 retry checks passed")
