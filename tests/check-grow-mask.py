# SPDX-License-Identifier: GPL-3.0-only
"""Compare GrowMask against the pinned SciPy node on CPU without loading weights."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import torch


def load(root, name):
    spec = importlib.util.spec_from_file_location(name, root / "comfy_extras/nodes_mask.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GrowMask.execute


def main():
    runtime, original, candidate = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime.resolve()))
    sys.argv[1:] = ["--cpu", "--disable-api-nodes"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes

    before = load(original, "reference_mask")
    after = load(candidate, "candidate_mask")
    rng = torch.Generator().manual_seed(803)
    count = 0
    for shape in [(1, 1), (2, 1, 13), (1, 12, 1), (2, 3, 7), (2, 2, 9, 16), (1, 33, 57)]:
        values = torch.randint(0, 100, shape, generator=rng).transpose(-1, -2)
        for dtype in (torch.bool, torch.uint8, torch.float32, torch.float64):
            mask = (values > 55) if dtype == torch.bool else values.to(dtype)
            if mask.is_floating_point():
                mask = mask / 37 - 1
            saved = mask.clone()
            for tapered in (True, False):
                for r in (-100, -16, -8, -4, -2, -1, 0, 1, 2, 3, 5, 8, 17, 100):
                    expected = before(mask, r, tapered).result[0]
                    actual = after(mask, r, tapered).result[0]
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    assert torch.equal(mask, saved) and actual.data_ptr() != mask.data_ptr()
                    count += 1

    mask = torch.rand((1, 7, 13), generator=rng)
    mask[0, 2, 3] = float("nan")
    for tapered in (True, False):
        for r in (-3, 3):
            expected = before(mask, r, tapered).result[0]
            actual = after(mask, r, tapered).result[0]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
            count += 1

    mask = torch.rand((1, 65, 65), generator=rng)
    with patch.object(torch, "maximum", wraps=torch.maximum) as op:
        actual = after(mask, 32, False).result[0]
        assert op.call_count == 6 * 4  # Four directions per round.
    assert torch.equal(actual, before(mask, 32, False).result[0])
    print(f"{count + 1} CPU cases matched. Square radius 32 used six rounds.")


if __name__ == "__main__":
    main()
