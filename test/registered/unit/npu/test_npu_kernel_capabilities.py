import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.npu.kernel_capabilities import (
    get_copy_mamba_slots,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="base-a-test-1-npu-a2")


class TestNpuKernelCapabilities(CustomTestCase):
    def tearDown(self):
        get_copy_mamba_slots.cache_clear()

    def test_copy_mamba_slots_handles_older_package(self):
        with patch(
            "sglang.srt.hardware_backend.npu.kernel_capabilities.importlib.import_module",
            return_value=SimpleNamespace(),
        ):
            self.assertIsNone(get_copy_mamba_slots())

    def test_copy_mamba_slots_accepts_new_api(self):
        def fn():
            pass

        with patch(
            "sglang.srt.hardware_backend.npu.kernel_capabilities.importlib.import_module",
            return_value=SimpleNamespace(copy_mamba_slots=fn),
        ):
            self.assertIs(get_copy_mamba_slots(), fn)


if __name__ == "__main__":
    unittest.main()
