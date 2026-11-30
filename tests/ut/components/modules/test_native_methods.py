# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Native method replacement preserves VAE entry points and rotary precision."""

from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

from hyper_parallel.components.modules.native_methods import bind_native_methods, video_rotary_frequencies
from hyper_parallel.models.replacement import MethodReplacementSpec, apply_method_replacements


class NativeVideoPolicy(nn.Module):
    """Model the native VAE lazy compilation entry point."""

    def __init__(self) -> None:
        super().__init__()
        self.vae = SimpleNamespace(model=SimpleNamespace(encode=lambda value: value * 2))
        self.freqs = tuple(torch.randn(8, width, dtype=torch.complex128) for width in (2, 3, 4))

    def encode(self, value: torch.Tensor) -> torch.Tensor:
        """Invoke the native cache while retaining the original result handling."""
        if not hasattr(self, "_vae_encode_compiled"):
            raise RuntimeError("Would compile CUDA graphs")
        return self._vae_encode_compiled(value).clone()

    def get_freqs(self, f: int, h: int, w: int) -> torch.Tensor:
        """Compose the reference complex frequency grid."""
        return torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1)


class TestNativeMethods(TestCase):
    """Use the public replacement lifecycle with native method signatures."""

    def test_bind_eager_encode_and_rotary_tables(self) -> None:
        """Preserve the original entry point and exactly match complex128 frequencies."""
        wrapper = nn.Module()
        wrapper.policy = NativeVideoPolicy()
        expected = wrapper.policy.get_freqs(2, 3, 4)
        apply_method_replacements(wrapper, [
            MethodReplacementSpec("policy.encode", bind_native_methods),
            MethodReplacementSpec("policy.get_freqs", video_rotary_frequencies),
        ], context={"method_bindings": {"policy.encode": {"_vae_encode_compiled": "vae.model.encode"}}})
        torch.testing.assert_close(wrapper.policy.get_freqs(f=2, h=3, w=4), expected, rtol=0, atol=0)
        torch.testing.assert_close(wrapper.policy.encode(torch.ones(3)), torch.full((3,), 2.0))
        with self.assertRaisesRegex(ValueError, "enough rows"):
            wrapper.policy.get_freqs(9, 3, 4)

    def test_invalid_bindings_do_not_mutate_the_model(self) -> None:
        """Validate every cache name before installing any binding."""
        policy = NativeVideoPolicy()
        with self.assertRaisesRegex(ValueError, "cache name"):
            bind_native_methods(policy, "policy.encode", policy.encode, {"method_bindings": {
                "policy.encode": {"_vae_encode_compiled": "vae.model.encode", "forward": "vae.model.encode"},
            }})
        self.assertFalse(hasattr(policy, "_vae_encode_compiled"))
