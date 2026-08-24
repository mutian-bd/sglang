import unittest
from unittest.mock import patch

import torch

from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    apply_interleaved_rope,
    apply_interleaved_rope_triton,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="base-a-test-1-npu-a2")


class TestNpuMropeInterleave(CustomTestCase):
    @torch.no_grad()
    def test_triton_matches_native(self):
        cases = [
            ([11, 11, 10], 1, torch.bfloat16),
            ([11, 11, 10], 127, torch.bfloat16),
            ([11, 11, 10], 1024, torch.bfloat16),
            ([24, 20, 20], 257, torch.float16),
        ]
        torch.manual_seed(11)
        for sections, num_tokens, dtype in cases:
            with self.subTest(
                sections=sections, num_tokens=num_tokens, dtype=str(dtype)
            ):
                x = torch.randn(
                    3,
                    num_tokens,
                    sum(sections),
                    device="npu",
                    dtype=dtype,
                )
                expected = apply_interleaved_rope(x, sections)
                actual = apply_interleaved_rope_triton(x, sections)
                torch.npu.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @staticmethod
    def _make_rope_inputs(query_heads=1):
        rope = MRotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=256,
            base=10_000,
            is_neox_style=False,
            dtype=torch.bfloat16,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        ).to("npu")
        positions = torch.arange(16, device="npu").repeat(3, 1)
        query = torch.randn(16, query_heads * 64, device="npu", dtype=torch.bfloat16)
        key = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
        return rope, positions, query, key

    @torch.no_grad()
    def test_explicit_torch_backend_does_not_call_triton_interleave(self):
        rope, positions, query, key = self._make_rope_inputs()
        with patch(
            "sglang.srt.layers.rotary_embedding.mrope.apply_interleaved_rope_triton",
            side_effect=AssertionError("TORCH backend called Triton"),
        ):
            rope(positions, query, key, backend=KernelBackend.TORCH)

    @torch.no_grad()
    def test_large_npu_hidden_size_uses_triton_interleave(self):
        rope, positions, query, key = self._make_rope_inputs(query_heads=65)
        with patch(
            "sglang.srt.layers.rotary_embedding.mrope.apply_interleaved_rope_triton",
            wraps=apply_interleaved_rope_triton,
        ) as interleave:
            rope.forward_npu(positions, query, key)

        self.assertEqual(interleave.call_count, 2)


if __name__ == "__main__":
    unittest.main()
