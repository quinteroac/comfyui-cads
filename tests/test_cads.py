import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from __init__ import cads_wrapper  # noqa: E402


def run(chaos, sigma, context, seed=0, sigma_max=1.0, by_name=False, direct=None, seen=None):
    seen = {} if seen is None else seen

    def executor(x, timestep, context, *args, **kwargs):
        seen["context"] = context
        seen["direct"] = kwargs.get("direct_context")
        return x
    options = {"sigmas": torch.tensor([sigma])}
    wrapper = cads_wrapper(chaos, seed, sigma_max)
    extra = {} if direct is None else {"direct_context": direct}
    if by_name:
        wrapper(executor, torch.zeros(1), torch.zeros(1), context, None, None, transformer_options=options, **extra)
    else:
        wrapper(executor, torch.zeros(1), torch.zeros(1), context, options, **extra)
    return seen["context"]


class TestCADS(unittest.TestCase):
    def setUp(self):
        self.context = torch.randn(2, 12, 16) * 3 + 1

    def test_chaos_zero_changes_nothing(self):
        self.assertTrue(torch.equal(run(0, 1.0, self.context), self.context))

    def test_low_noise_changes_nothing(self):
        self.assertTrue(torch.equal(run(100, 0.9, self.context), self.context))

    def test_keeps_mean_and_spread(self):
        out = run(50, 1.0, self.context)
        self.assertFalse(torch.equal(out, self.context))
        for b in range(2):
            self.assertAlmostEqual(out[b].mean().item(), self.context[b].mean().item(), places=4)
            self.assertAlmostEqual(out[b].std().item(), self.context[b].std().item(), places=4)

    def test_each_image_gets_its_own_noise(self):
        same = self.context[:1].repeat(2, 1, 1)
        out = run(50, 1.0, same)
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_same_seed_same_result(self):
        self.assertTrue(torch.equal(run(50, 1.0, self.context, seed=7), run(50, 1.0, self.context, seed=7)))
        self.assertFalse(torch.equal(run(50, 1.0, self.context, seed=7), run(50, 1.0, self.context, seed=8)))

    def test_padding_stays_zero(self):
        padded = torch.nn.functional.pad(self.context, (0, 0, 0, 4))
        out = run(50, 1.0, padded)
        self.assertTrue(torch.equal(out[:, 12:], torch.zeros_like(out[:, 12:])))

    def test_options_by_name_and_sigma_scale(self):
        out = run(50, 14.0, self.context, sigma_max=14.0, by_name=True)
        self.assertFalse(torch.equal(out, self.context))

    def test_ming_direct_context(self):
        direct = torch.randn(2, 30, 8)
        seen = {}
        run(50, 1.0, self.context, by_name=True, direct=direct, seen=seen)
        self.assertFalse(torch.equal(seen["direct"], direct))
        seen = {}
        run(50, 0.5, self.context, by_name=True, direct=direct, seen=seen)
        self.assertTrue(torch.equal(seen["direct"], direct))


if __name__ == "__main__":
    unittest.main()
