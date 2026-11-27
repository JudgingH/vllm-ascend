# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu
from torch.nn import functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Atlas A3 kernel")

HIDDEN = 5120
RANK = 1280
HEAD_DIM = 512
BLOCK_SIZE = 128
ROPE_DIM = 64
EPSILON = 1e-20
SENTINEL = 17


@pytest.mark.parametrize(
    "tokens, heads",
    [(1, 1), (3, 64), (128, 8), (129, 16), (192, 3), (193, 32), (384, 8), (385, 3), (4096, 1)],
)
def test_dsv41_mla_prolog(tokens, heads):
    _check_mla_prolog(tokens, heads, replay=False)


@pytest.mark.parametrize("tokens, heads", [(3, 16), (385, 3)])
def test_dsv41_mla_prolog_aclgraph_replay(tokens, heads):
    _check_mla_prolog(tokens, heads, replay=True)


def _apply_reference_rope(tensor, cos, sin):
    tail = tensor[..., -ROPE_DIM:].float()
    pairs = tail.unflatten(-1, (ROPE_DIM // 2, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    tensor[..., -ROPE_DIM:] = tail * cos.squeeze(1) + rotated * sin.squeeze(1)


def _check_mla_prolog(tokens, heads, *, replay):
    assert enable_custom_op()
    if not hasattr(torch.ops._C_ascend, "dsv41_mla_prolog"):
        pytest.skip("A3 build does not include the optional ASC MLA prolog")
    torch.manual_seed(2026)
    device = "npu"
    dtype = torch.bfloat16
    x = torch.randn(tokens, HIDDEN, dtype=dtype, device=device)
    wqa = torch.randn(RANK, HIDDEN, dtype=dtype, device=device) / HIDDEN**0.5
    wkv = torch.randn(HEAD_DIM, HIDDEN, dtype=dtype, device=device) / HIDDEN**0.5
    gamma_qa = torch.ones(RANK, dtype=dtype, device=device)
    gamma_kv = torch.ones(HEAD_DIM, dtype=dtype, device=device)
    wqb = torch.randint(-16, 16, (RANK, heads * HEAD_DIM), dtype=torch.int8, device=device)
    wqb = torch_npu.npu_format_cast(wqb, ACL_FORMAT_FRACTAL_NZ)
    wqb_scale = torch.full((heads * HEAD_DIM,), 0.003, dtype=dtype, device=device)
    angles = torch.randn(tokens, 1, 1, ROPE_DIM // 2, device=device).repeat_interleave(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()

    # Start on the last row of page zero, keeping valid slots unique and crossing page boundaries.
    pages = max(3, (2 * BLOCK_SIZE - 2 + tokens) // BLOCK_SIZE)
    valid_slots = list(range(BLOCK_SIZE - 1, BLOCK_SIZE - 1 + tokens))
    if tokens >= 3:
        valid_slots[-2:] = [-1, 1 << 33]
    slots = torch.tensor(valid_slots, dtype=torch.int64, device=device)
    # Preserve padding between rows and pages and exercise both accepted cache ranks.
    cache = torch.full((pages, BLOCK_SIZE + 2, 1, HEAD_DIM + 16), SENTINEL, dtype=dtype, device=device)
    cache_view = cache[:, :BLOCK_SIZE, :, :HEAD_DIM]
    if replay:
        cache_view = cache_view.squeeze(2)
    args = (x, wqa, gamma_qa, wqb, wqb_scale, wkv, gamma_kv, cos, sin)

    def reference():
        qr, _ = torch_npu.npu_rms_norm(F.linear(x, wqa), gamma_qa, EPSILON)
        kv, _ = torch_npu.npu_rms_norm(F.linear(x, wkv), gamma_kv, EPSILON)
        q_int8, token_scale = torch_npu.npu_dynamic_quant(qr)
        q = torch_npu.npu_quant_matmul(q_int8, wqb, wqb_scale, pertoken_scale=token_scale, output_dtype=dtype)
        q = q.view(tokens, heads, HEAD_DIM)
        kv = kv.view(tokens, 1, HEAD_DIM)
        _apply_reference_rope(q, cos, sin)
        _apply_reference_rope(kv, cos, sin)
        return q, qr, kv.squeeze(1)

    def fused_write():
        return torch.ops._C_ascend.dsv41_mla_prolog(*args, slots, cache_view, EPSILON)

    def check_outputs(q, qr, expected_slots):
        q_ref, qr_ref, kv_ref = reference()
        q_dense, qr_dense, kv_dense = torch.ops._C_ascend.dsv41_mla_prolog_no_cache(*args, EPSILON)
        torch.testing.assert_close(q, q_ref, rtol=0.03, atol=0.03)
        torch.testing.assert_close(qr, qr_ref, rtol=0.02, atol=0.02)
        torch.testing.assert_close(kv_dense, kv_ref, rtol=0.02, atol=0.02)
        torch.testing.assert_close(q, q_dense, rtol=0, atol=0)
        torch.testing.assert_close(qr, qr_dense, rtol=0, atol=0)

        selected = [(index, slot) for index, slot in enumerate(expected_slots) if 0 <= slot < pages * BLOCK_SIZE]
        indices = torch.tensor([index for index, _ in selected], dtype=torch.int64, device=device)
        page_indices = torch.tensor([slot // BLOCK_SIZE for _, slot in selected], dtype=torch.int64, device=device)
        row_indices = torch.tensor([slot % BLOCK_SIZE for _, slot in selected], dtype=torch.int64, device=device)
        expected = torch.full_like(cache, SENTINEL)
        expected[page_indices, row_indices, 0, :HEAD_DIM] = kv_dense.index_select(0, indices)
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    if replay:
        # Capture with dummy slots, then change input, RoPE and the cache write mask at replay time.
        slots.fill_(-1)
        fused_write()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            q, qr = fused_write()

        for live_slots in ([127, 128, 1 << 33], [256]):
            replay_slots = live_slots + [-1] * (tokens - len(live_slots))
            x.normal_()
            angles = torch.randn_like(angles[..., ::2]).repeat_interleave(2, dim=-1)
            cos.copy_(angles.cos())
            sin.copy_(angles.sin())
            slots.copy_(torch.tensor(replay_slots, dtype=slots.dtype, device=device))
            cache.fill_(SENTINEL)
            graph.replay()
            check_outputs(q, qr, replay_slots)
    else:
        check_outputs(*fused_write(), valid_slots)
