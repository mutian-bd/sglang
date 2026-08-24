import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
    TritonGDNKernel,
    _supports_npu_gdn_direct_state_api,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="base-a-test-1-npu-a2")


class TestNpuGdnDirectState(CustomTestCase):
    def test_capability_detection(self):
        def old_kernel(q, k, v, initial_state=None):
            pass

        def new_kernel(
            q,
            k,
            v,
            initial_state=None,
            initial_state_indices=None,
            inplace_final_state=False,
        ):
            pass

        self.assertFalse(_supports_npu_gdn_direct_state_api(old_kernel))
        self.assertTrue(_supports_npu_gdn_direct_state_api(new_kernel))

    def _run_extend(self, states, returned_final):
        cache_indices = torch.tensor([1, 3], device="npu", dtype=torch.int32)
        captured = {}

        def fake_chunk_gdn(*args, **kwargs):
            captured.update(kwargs)
            return kwargs["q"], returned_final, None

        with patch(
            "sglang.srt.layers.attention.linear.kernels.gdn_triton.chunk_gated_delta_rule",
            side_effect=fake_chunk_gdn,
        ):
            _, final_state, _ = TritonGDNKernel().extend(
                q=torch.empty(1, 2, 1, 4, device="npu", dtype=torch.bfloat16),
                k=torch.empty(1, 2, 1, 4, device="npu", dtype=torch.bfloat16),
                v=torch.empty(1, 2, 2, 8, device="npu", dtype=torch.bfloat16),
                g=torch.empty(1, 2, 2, device="npu", dtype=torch.float32),
                beta=torch.empty(1, 2, 2, device="npu", dtype=torch.bfloat16),
                ssm_states=states,
                cache_indices=cache_indices,
                query_start_loc=torch.tensor([0, 1, 2], device="npu"),
            )
        return captured, final_state, cache_indices

    def test_noncontiguous_state_pool_uses_legacy_compact_path(self):
        states = torch.randn(5, 2, 4, 8, device="npu", dtype=torch.bfloat16).transpose(
            -1, -2
        )
        returned_final = torch.empty(2, 2, 8, 4, device="npu", dtype=torch.float32)

        captured, final_state, cache_indices = self._run_extend(states, returned_final)

        self.assertTrue(captured["initial_state"].is_contiguous())
        self.assertEqual(captured["initial_state"].shape[0], cache_indices.numel())
        self.assertNotIn("initial_state_indices", captured)
        self.assertNotIn("inplace_final_state", captured)
        self.assertIs(final_state, returned_final)

    def test_contiguous_state_pool_uses_direct_inplace_path(self):
        states = torch.randn(5, 2, 4, 8, device="npu", dtype=torch.bfloat16)

        captured, _, cache_indices = self._run_extend(states, None)

        self.assertIs(captured["initial_state"], states)
        self.assertIs(captured["initial_state_indices"], cache_indices)
        self.assertTrue(captured["inplace_final_state"])


if __name__ == "__main__":
    unittest.main()
