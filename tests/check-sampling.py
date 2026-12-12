# SPDX-License-Identifier: GPL-3.0-only
"""Compare CPU sampler steps against the pinned source using synthetic inputs."""
import importlib.util
from pathlib import Path
import sys
import weakref

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stub:
    def __init__(self):
        self.inner_model = self.model_sampling = self.model_patcher = self
        self.previous = lambda: None
        self.retained = 0

    def get_model_object(self, name):
        return self.model_sampling

    def noise_scaling(self, sigma, noise, x):
        return x + noise * sigma

    def __call__(self, x, sigma, **kwargs):
        self.retained += self.previous() is not None
        result = x * 0.25 + sigma
        self.previous = weakref.ref(result)
        return result


def run(module, name, sigmas):
    torch.manual_seed(803)
    stub = Stub()
    trace = []
    x = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4)
    output = getattr(module, "sample_" + name)(
        stub, x, sigmas.clone(), disable=True, extra_args={"seed": 803},
        callback=lambda data: trace.append(data["denoised"].clone()))
    return torch.stack(trace + [output]), stub.retained


def main():
    runtime, original, candidate = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime.resolve()))
    sys.argv[1:] = ["--cpu", "--disable-api-nodes"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.samplers

    path = "comfy/k_diffusion/sampling.py"
    before = load("comfy.k_diffusion.reference", original / path)
    after = load("comfy.k_diffusion.candidate", candidate / path)
    names = ("euler euler_ancestral euler_ancestral_RF lms dpmpp_2m dpmpp_3m_sde "
             "ddpm lcm ipndm ipndm_v deis res_multistep gradient_estimation er_sde").split()
    for name in names:
        for steps in (1, 6):
            sigmas = torch.linspace(0.75, 0, steps + 1)
            expected, old = run(before, name, sigmas)
            actual, new = run(after, name, sigmas)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if name == "euler":
                assert (old, new) == (steps - 1, 0)

    nodes = load("comfy_extras.nodes_custom_sampler", candidate / "comfy_extras/nodes_custom_sampler.py")
    for steps in (0, 1, 4, 9):
        sigmas = torch.arange(steps, -1, -1)
        for denoise in (0, 0.01, 0.5, 1):
            high, low = nodes.SplitSigmasDenoise.execute(sigmas, denoise).result
            assert len(low) == round(steps * denoise) + 1
            assert high[-1] == low[0]
            assert torch.equal(torch.cat((high, low[1:])), sigmas)
    print("28 sampler comparisons and 16 split checks passed")


if __name__ == "__main__":
    main()
