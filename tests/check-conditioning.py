# SPDX-License-Identifier: GPL-3.0-only
"""Compare pinned and patched conditioning with synthetic tensors on CPU."""
import argparse
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import torch


class Model:
    def __init__(self, free, output_dtype):
        self.current_patcher = self
        self.free = free
        self.output_dtype = output_dtype

    def prepare_state(self, timestep):
        pass

    def get_free_memory(self, device):
        return self.free

    def memory_required(self, shape, cond_shapes):
        return 1

    def apply_hooks(self, hooks):
        return {}

    def apply_model(self, x, timestep, transformer_options):
        chunks = x.chunk(len(transformer_options["uuids"]))
        return torch.cat([part.to(self.output_dtype) + i
                          for i, part in zip(transformer_options["uuids"], chunks)])


def load_sampler(path, name):
    spec = importlib.util.spec_from_file_location(f"comfy.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_root", type=Path)
    parser.add_argument("reference", type=Path, help="Original comfy/samplers.py from the pinned source")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfy_root.resolve()))
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv[1:] = ["--cpu", "--disable-api-nodes"]
    reference = load_sampler(args.reference, "_conditioning_reference")
    candidate = load_sampler(args.candidate or args.comfy_root / "comfy/samplers.py", "_conditioning_candidate")

    def cond(i, **kwargs):
        return {"model_conds": {}, "uuid": i, **kwargs}

    torch.set_num_threads(1)
    checks = 0
    for shape in [(2, 3, 16, 16), (2, 3, 4, 16, 16)]:
        base = torch.linspace(-0.5, 0.5, steps=torch.Size(shape).numel()).reshape(shape)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = base.to(dtype)
            sigma = torch.ones(x.shape[0])
            mask = torch.rand((1, *shape[2:]), generator=torch.Generator().manual_seed(803)).to(dtype)
            uniform = cond(1, strength=0.876)
            cropped = cond(2, area=(12, 12, 2, 2))
            masked = cond(3, mask=mask, mask_strength=0.345)
            default = cond(4, default=True)
            cases = [
                [[uniform], [cond(5, strength=0.23)]],
                [[uniform, cropped], [masked]],
                [[cropped, masked, default], [uniform], None],
                [[cond(1, timestep_start=0.5)], [], None],
                [[cond(2, strength=0.0), cond(3, strength=torch.tensor(0.56))]],
                [[cond(3, mask=mask, area=(12, 12, 2, 2)), default]],
                [[cond(2, mask=mask.float()), uniform], [default]],
            ]
            for free in (0, 100):
                for output_dtype in dict.fromkeys((torch.float32, dtype)):
                    for conditions in cases:
                        expected = reference.calc_cond_batch(Model(free, output_dtype), conditions, x, sigma, {})
                        actual = candidate.calc_cond_batch(Model(free, output_dtype), conditions, x, sigma, {})
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                        checks += 1

    x = torch.ones(1, 4, 16, 16)
    sigma = torch.ones(1)
    assert candidate.get_area_and_mult(cond(1), x, sigma).mult.shape == x.shape
    assert candidate.get_area_and_mult(cond(1), x, sigma, compact=True).mult.ndim == 0

    def buffers_at_forward(sampler):
        model = Model(100, x.dtype)
        apply = model.apply_model
        counts = []
        with (
            patch.object(torch, "zeros_like", wraps=torch.zeros_like) as zeros,
            patch.object(torch, "ones_like", wraps=torch.ones_like) as ones,
        ):
            def record(*args, **kwargs):
                counts.append(zeros.call_count + ones.call_count)
                return apply(*args, **kwargs)

            model.apply_model = record
            sampler.calc_cond_batch(model, [[cond(1)], [cond(2)]], x, sigma, {})
        return counts

    assert buffers_at_forward(reference) == [6]
    assert buffers_at_forward(candidate) == [0]
    print(f"{checks} CPU cases match the pinned sampler. Full-size conditioning buffers before the first forward: 6 to 0.")


if __name__ == "__main__":
    main()
