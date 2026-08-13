"""Numerical-stability tests for the Light Hamburger decoder."""

import unittest

import torch

from siclib.models.decoders.light_hamburger import NMF2D


class TestNMFPrecision(unittest.TestCase):
    def test_half_precision_input_has_finite_backward(self):
        module = NMF2D()
        module.D = 32
        module.R = 8
        module.train_steps = 3

        inputs = torch.rand(2, 32, 8, 8, dtype=torch.float16, requires_grad=True)
        output = module(inputs)
        output.float().square().mean().backward()

        self.assertEqual(output.dtype, torch.float16)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_nmf_computation_is_float32_under_autocast(self):
        module = NMF2D()
        module.D = 32
        module.R = 8
        module.train_steps = 3

        inputs = torch.rand(2, 32, 8, 8, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            output = module(inputs.to(torch.bfloat16))
            loss = output.float().abs().mean()
        loss.backward()

        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(inputs.grad).all())


if __name__ == "__main__":
    unittest.main()
