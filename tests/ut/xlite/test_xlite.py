# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the xlite hybrid MTP state-table metadata path.

Covers the align-mode (prefix caching) relaxation: the gathered per-token state window
must convert to the widened ``[rows, W+4]`` descriptor instead of silently degrading to
the single-page C=1 layout, and spec configurations without an xlite state-table
counterpart (RecoverSSM, adaptive verification, prefill checkpoint blocks) must fail fast.
"""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.kv_cache_interface import MambaSpec


def _install_xlite_stub() -> None:
    """Make ``vllm_ascend.xlite.xlite`` importable on hosts without the GVirt binding."""
    binding = types.ModuleType("xlite._C")
    for name in (
        "AttnDSA",
        "AttnHybridGdn",
        "AttnHybridKda",
        "AttnMetaV2",
        "AttnMHA",
        "AttnMLA",
        "Model",
        "ModelConfig",
        "Runtime",
        "ScoringFuncSigmoid",
        "ScoringFuncSoftmax",
    ):
        setattr(binding, name, MagicMock())
    pkg = sys.modules.get("xlite")
    if pkg is None:
        pkg = types.ModuleType("xlite")
        sys.modules["xlite"] = pkg
    if not hasattr(pkg, "_C"):
        pkg._C = binding  # type: ignore[attr-defined]
    sys.modules.setdefault("xlite._C", binding)


try:
    import xlite._C  # noqa: F401
except ImportError:
    _install_xlite_stub()

from vllm_ascend.xlite.xlite import HybridXliteBase, XliteWrapper  # noqa: E402


def _make_wrapper(conv_kernel_dim: int = 4) -> XliteWrapper:
    """A metadata-path-only XliteWrapper: no runtime, device, or model objects."""
    wrapper = object.__new__(XliteWrapper)
    wrapper._mamba_state_tables = {}
    wrapper._linear_conv_kernel_dim = conv_kernel_dim
    return wrapper


def _fake_align_gather(table, seq_lens, spec, align, num_speculative_blocks):
    """Native align gather semantics: window anchored at (seq_lens-1)//block_size."""
    anchor = ((seq_lens.to(torch.int64) - 1) // spec.block_size).clamp(min=0)
    offsets = torch.arange(1 + num_speculative_blocks)
    return table.gather(1, (anchor.unsqueeze(1) + offsets).to(torch.int64))


class TestAcceptedStatePage(unittest.TestCase):
    """The widened [rows, W+4] conversion from a scheduler-layout [rows, W] table."""

    def test_spec_and_non_spec_rows(self):
        wrapper = _make_wrapper(conv_kernel_dim=4)
        # W = 3: col 0 live page, cols 1-2 draft-token write pages (token 0 = committed).
        table = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
        num_accepted = torch.tensor([3, 0], dtype=torch.int32)
        lens = torch.tensor([3, 1], dtype=torch.int32)
        out = wrapper._accepted_state_page(0, table, num_accepted, lens)
        self.assertEqual(out.shape, (2, 7))
        # Spec row (accepted 3): read page = accepted snapshot col 2; snapshot window is
        # the table itself; conv page = live; conv readRow = accepted-1; writeRows = K-1+span-1.
        self.assertEqual(out[0].tolist(), [12, 10, 11, 12, 10, 2, 5])
        # Non-spec row (span 1): read = live; live exposed only at the span-length column.
        self.assertEqual(out[1].tolist(), [20, 20, 0, 0, 20, 0, 3])

    def test_buffer_reuse_keeps_address_stable(self):
        wrapper = _make_wrapper()
        table = torch.tensor([[5, 6]], dtype=torch.int32)
        num_accepted = torch.tensor([2], dtype=torch.int32)
        lens = torch.tensor([2], dtype=torch.int32)
        first = wrapper._accepted_state_page(3, table, num_accepted, lens)
        second = wrapper._accepted_state_page(3, table, num_accepted, lens)
        self.assertIs(first, second)


class TestAlignModeMtpStateTable(unittest.TestCase):
    """The align (prefix-caching) branch must widen under MTP, not degrade to C=1."""

    EXTRA_GID = 1

    def _run_append(self, *, num_speculative_blocks, num_prefill_checkpoint_blocks=0):
        wrapper = _make_wrapper(conv_kernel_dim=4)
        wrapper.adapter_xlite_model = SimpleNamespace(_resolve_attn_group_ids=lambda groups: (0, [self.EXTRA_GID]))
        wrapper.npu_runner = SimpleNamespace(
            attn_groups=[[SimpleNamespace(kv_cache_group_id=self.EXTRA_GID, kernel_block_size=None)]],
            block_tables=SimpleNamespace(input_block_tables=None),
        )
        meta = SimpleNamespace(
            lens_cpu=[3, 1],
            lens=torch.tensor([3, 1], dtype=torch.int32),
            cached_lens=torch.tensor([7, 0], dtype=torch.int32),
            block_tables=[torch.zeros((2, 4), dtype=torch.int32)],
        )
        # Positional align table [2, 8]; the fake gather (block_size=1, num_spec=2) picks
        # row 0 cols 9..11 -> [19, 20, 21] and row 1 cols 0..2 -> [18, 19, 20].
        by_group = {
            self.EXTRA_GID: SimpleNamespace(
                block_table_tensor=torch.arange(16, dtype=torch.int32).reshape(2, 8) + 10,
                seq_lens=torch.tensor([10, 1], dtype=torch.int32),
            )
        }
        group = SimpleNamespace(
            kv_cache_specs={
                "linear": MambaSpec(
                    shapes=((4, 4),),
                    dtypes=(torch.float32,),
                    block_size=1,
                    num_speculative_blocks=num_speculative_blocks,
                )
            },
            manager_config=SimpleNamespace(
                params=SimpleNamespace(
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_speculative_blocks,
                    num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
                )
            ),
        )
        num_accepted = torch.tensor([3, 0], dtype=torch.int32) if num_speculative_blocks > 0 else None
        with patch(
            "vllm.v1.attention.backends.utils.mamba_get_block_table_tensor",
            new=_fake_align_gather,
        ):
            wrapper._append_extra_block_tables(
                meta, by_group, {self.EXTRA_GID: group}, is_dummy=False, num_accepted=num_accepted
            )
        return meta.block_tables[1]

    def test_mtp_converts_gathered_window_to_widened_table(self):
        out = self._run_append(num_speculative_blocks=2)
        self.assertEqual(out.shape, (2, 7))
        # Row 0: gathered [19, 20, 21], accepted 3, span 3, K=4 — read page = gathered
        # col 2 (the accepted snapshot), snapshot window = gathered row, conv page =
        # running page 19, readRow 2, writeRows 3+4-2.
        self.assertEqual(out[0].tolist(), [21, 19, 20, 21, 19, 2, 5])
        # Row 1: gathered [18, 19, 20], non-spec span 1 — read = live, live only at the
        # span-length column, readRow 0, writeRows K-1.
        self.assertEqual(out[1].tolist(), [18, 18, 0, 0, 18, 0, 3])

    def test_without_spec_align_keeps_single_page_descriptor(self):
        out = self._run_append(num_speculative_blocks=0)
        self.assertEqual(out.shape, (2, 1))
        self.assertEqual(out[:, 0].tolist(), [19, 18])

    def test_prefill_checkpoint_blocks_rejected(self):
        with self.assertRaisesRegex(ValueError, "prefill checkpoint blocks"):
            self._run_append(num_speculative_blocks=2, num_prefill_checkpoint_blocks=1)


class TestSpecStatePreconditions(unittest.TestCase):
    """Startup guards for spec configurations without an xlite state-table counterpart."""

    @staticmethod
    def _vllm_config(*, num_spec=3, use_replayssm=False, adaptive=False):
        return SimpleNamespace(
            speculative_config=(
                None
                if num_spec is None
                else SimpleNamespace(
                    num_speculative_tokens=num_spec,
                    enable_adaptive_verification=adaptive,
                )
            ),
            cache_config=SimpleNamespace(use_replayssm=use_replayssm),
        )

    def test_unsupported_spec_configs_rejected(self):
        for name, cfg in (
            ("replayssm", self._vllm_config(use_replayssm=True)),
            ("adaptive", self._vllm_config(adaptive=True)),
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                HybridXliteBase._validate_spec_state_preconditions(cfg)

    def test_guards_only_apply_with_spec_decode(self):
        for name, cfg in (
            ("clean spec", self._vllm_config()),
            ("no spec", self._vllm_config(num_spec=None)),
            ("replayssm without spec", self._vllm_config(num_spec=None, use_replayssm=True)),
            ("adaptive without spec", self._vllm_config(num_spec=0, adaptive=True)),
        ):
            with self.subTest(name=name):
                HybridXliteBase._validate_spec_state_preconditions(cfg)


if __name__ == "__main__":
    unittest.main()
