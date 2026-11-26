# Check the NVFP4 MegaMoE training store.
#
# With a store the kernel must give the same output bit for bit, and the store must hold, for
# every pool row of a real token, its source (rank, token, top-k slot, local expert), the FC1
# output, the activation and the FC2 input the kernel used. The FC2 input is compared byte for
# byte against the kernel's own L2 activation buffer (the ring covers the whole pool at
# --num-max-tokens-per-rank >= 6144); FC1 output and activation against independent FP32
# references (they come out of tensor-core and fast-math arithmetic).
#
# Usage:
#   python3 sgl_deep_gemm/tests/test_mega_moe_train_store.py --num-processes 4 --layout trtllm

import argparse
import sys
import torch
import torch.distributed as dist
from typing import Tuple

import deep_gemm
from deep_gemm.utils import per_token_cast_to_nvfp4, transform_ue4m3_sf_into_required_layout
from deep_gemm.utils.dist import dist_print, init_dist

GRAN_K = 16
SWIGLU_ALPHA = 1.702
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def cast_weights(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-expert NVFP4: packed codes, the kernel's SF layout, and the FP32 SFs."""
    num_groups, n, k = w.shape
    packed = torch.empty((num_groups, n, k // 2), device='cuda', dtype=torch.int8)
    sf = torch.empty((num_groups, n, k // GRAN_K), device='cuda', dtype=torch.float)
    for i in range(num_groups):
        packed[i], sf[i] = per_token_cast_to_nvfp4(w[i], gran_k=GRAN_K)
    return packed, transform_ue4m3_sf_into_required_layout(sf, n), sf


def e2m1_decode(packed: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 `[..., K / 2]` (even element in the low nibble) -> FP32 `[..., K]`."""
    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), device=packed.device)
    b = packed.view(torch.uint8).long()
    return lut[torch.stack((b & 0xF, b >> 4), dim=-1)].flatten(-2)


def nvfp4_values(packed: torch.Tensor, sf_e4m3: torch.Tensor) -> torch.Tensor:
    """Codes times E4M3 block scales (uint8 bytes or FP32 values), FP32."""
    values = e2m1_decode(packed)
    sf = sf_e4m3.view(torch.float8_e4m3fn).float() if sf_e4m3.dtype == torch.uint8 else sf_e4m3
    return (values.view(*values.shape[:-1], -1, GRAN_K) * sf.unsqueeze(-1)).flatten(-2)


def l1_to_trtllm(w: torch.Tensor) -> torch.Tensor:
    e, n, k = w.shape
    return w.view(e, n // 16, 2, 8, k).flip(2).reshape(e, n, k).contiguous()


def l2_to_trtllm(w: torch.Tensor) -> torch.Tensor:
    e, n, k = w.shape
    return w.view(e, n // 32, 8, 4, k).transpose(2, 3).reshape(e, n, k).contiguous()


def swap_l1_sf_halves(sf: torch.Tensor) -> torch.Tensor:
    e, mn, k = sf.shape
    return torch.empty_like(sf).copy_(sf.reshape(e, mn // 64, 2, 32, k).flip(2).reshape(e, mn, k))


def sf_to_trtllm(sf: torch.Tensor, is_l1: bool) -> torch.Tensor:
    e, mn, k_words = sf.shape
    src = sf.reshape(e, mn // 128, 128, k_words)
    if is_l1:
        gmem_of_slot = torch.arange(128, device=sf.device)
    else:
        s_idx = torch.arange(128, device=sf.device)
        gmem_of_slot = (s_idx % 4) + 32 * ((s_idx // 4) % 4) + 4 * (s_idx // 16)
    out = torch.empty((e, mn // 128, k_words, 128), dtype=sf.dtype, device=sf.device)
    out[:, :, :, gmem_of_slot] = src.permute(0, 1, 3, 2)
    return out.reshape(e, mn, k_words)


def swigluoai(h1: torch.Tensor, limit: float) -> torch.Tensor:
    g, u = h1.float().chunk(2, dim=-1)
    g = g.clamp(max=limit)
    u = u.clamp(min=-limit, max=limit)
    return g * torch.sigmoid(SWIGLU_ALPHA * g) * (u + 1.0)


def nvfp4_requant(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's NVFP4 quantization of FP32 rows: E4M3(amax * (1 / 6)), the values times the
    reciprocal scale, then `cvt.rn.satfinite.e2m1x2`, which keeps the sign of a zero.

    Returns (E2M1 codes with sign bit, E4M3 block scales, the scaled FP32 values)."""
    blocks = v.view(*v.shape[:-1], -1, GRAN_K)
    sf = (blocks.abs().amax(-1) * (1.0 / 6.0)).to(torch.float8_e4m3fn)
    sf_inv = torch.where(sf.float() > 0, 1.0 / sf.float(), torch.zeros_like(sf.float()))
    scaled = blocks * sf_inv.unsqueeze(-1)
    ax = scaled.abs().clamp(max=6.0)
    idx = ((ax > 0.25).int() + (ax >= 0.75).int() + (ax > 1.25).int() + (ax >= 1.75).int() +
           (ax > 2.5).int() + (ax >= 3.5).int() + (ax > 5.0).int())
    codes = idx + 8 * torch.signbit(scaled).int()
    return codes.flatten(-2), sf, scaled.flatten(-2)


def all_gather_rows(t: torch.Tensor, rows: int, group) -> list:
    """All-gather `t[:rows]` from every rank, each padded to the largest row count."""
    counts = [torch.zeros(1, dtype=torch.long, device='cuda') for _ in range(dist.get_world_size(group))]
    dist.all_gather(counts, torch.tensor([rows], device='cuda'), group=group)
    max_rows = max(int(c) for c in counts)
    padded = torch.zeros((max(max_rows, 1), *t.shape[1:]), dtype=t.dtype, device='cuda')
    padded[:rows] = t[:rows]
    out = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(out, padded, group=group)
    return [o[:int(c)] for o, c in zip(out, counts)]


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.backends.cuda.matmul.allow_tf32 = False
    hidden, inter = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_local = num_experts // num_ranks
    limit = args.activation_clamp

    # The same global weights on every rank; this rank owns experts [rank * E_loc, ...).
    torch.manual_seed(0)
    l1 = torch.randn((num_experts, inter * 2, hidden), dtype=torch.bfloat16, device='cuda') * 0.05
    l2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device='cuda') * 0.05
    l1_alphas = torch.rand((num_experts, 2), device='cuda') + 0.5
    l2_alphas = (torch.rand(num_experts, device='cuda') + 0.5) / 16.0
    local = slice(rank * num_local, (rank + 1) * num_local)
    l1_packed, l1_sf, l1_sf_values = cast_weights(l1[local].contiguous())
    l2_packed, l2_sf, _ = cast_weights(l2[local].contiguous())
    (mm_l1, mm_l1_sf), (mm_l2, mm_l2_sf) = deep_gemm.transform_weights_for_mega_moe(
        (l1_packed, l1_sf), (l2_packed, l2_sf), 'swigluoai', 'nvfp4xnvfp4')
    if args.layout == 'trtllm':
        weights = ((l1_to_trtllm(mm_l1), sf_to_trtllm(swap_l1_sf_halves(mm_l1_sf), True)),
                   (l2_to_trtllm(mm_l2), sf_to_trtllm(mm_l2_sf, False)))
    else:
        weights = ((mm_l1, mm_l1_sf), (mm_l2, mm_l2_sf))
    l1_alphas_local = l1_alphas[local].contiguous()
    l2_alphas_local = l2_alphas[local].contiguous()
    l2_act_scales = torch.full((num_local,), 16.0, device='cuda')

    # Per-rank tokens and routing; the last rank of an EP > 2 run is idle.
    torch.manual_seed(1000 + rank)
    num_tokens = 0 if (num_ranks > 2 and rank == num_ranks - 1) else args.num_tokens - 37 * rank
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 2
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_weights = torch.softmax(topk_weights, dim=-1) * 2.5

    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, args.num_max_tokens_per_rank, num_topk, hidden, inter,
        mma_type='nvfp4xnvfp4', activation='swigluoai')

    def run(train_store=None) -> torch.Tensor:
        if num_tokens > 0:
            deep_gemm.mega_moe_pre_dispatch(
                x, topk_idx.int(), topk_weights, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                num_tokens, group_size=GRAN_K, mma_type='nvfp4xnvfp4', buf_x_scales=buf.x_scales)
        else:
            buf.topk_idx.fill_(-1)
            buf.topk_weights.fill_(0.0)
        y = torch.empty((max(num_tokens, 1), hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.nvfp4_mega_moe(
            y, weights[0], weights[1], buf, activation='swigluoai', activation_clamp=limit,
            fast_math=True, use_x_scales=True, l1_alphas=l1_alphas_local,
            l2_alphas=l2_alphas_local, l2_act_scales=l2_act_scales,
            weight_layout=args.layout, train_store=train_store)
        torch.cuda.synchronize()
        return y[:num_tokens].clone()

    # Exact pool size: tokens per local expert from every rank's routing, padded to BLOCK_M.
    all_topk = all_gather_rows(topk_idx, num_tokens, group)
    counts = torch.zeros(num_local, dtype=torch.long, device='cuda')
    for ids in all_topk:
        mine = ids[(ids >= rank * num_local) & (ids < (rank + 1) * num_local)] - rank * num_local
        counts += torch.bincount(mine, minlength=num_local)
    block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks, num_experts, buf.num_max_tokens_per_rank, num_tokens, num_topk, 'nvfp4xnvfp4')
    padded = (counts + block_m - 1) // block_m * block_m
    num_rows = max(int(padded.sum()), 1)

    y_ref = run()
    assert torch.equal(run(), y_ref), 'MegaMoE output is not repeatable'
    store = deep_gemm.MegaMoETrainStore(num_rows, inter, torch.device('cuda'))
    # Last call before the buffer checks below: the dispatch may order a pool differently per call.
    y_train = run(store)
    assert torch.equal(y_train, y_ref), 'the training store changed the MegaMoE output'

    # Source metadata: every routed (rank, token, slot) exactly once, in its expert's rows.
    meta = store.src_metadata
    valid = meta[:, 0] >= 0
    assert int(valid.sum()) == int(counts.sum()), (int(valid.sum()), int(counts.sum()))
    offsets = torch.cumsum(padded, 0) - padded
    rows = torch.arange(num_rows, device='cuda')
    expert_of_row = torch.searchsorted(offsets + padded, rows, right=True)
    in_expert = (rows - offsets.gather(0, expert_of_row.clamp(max=num_local - 1))) < \
        counts.gather(0, expert_of_row.clamp(max=num_local - 1))
    assert torch.equal(valid, in_expert & (expert_of_row < num_local)), 'unexpected pool row layout'
    v_meta = meta[valid].long()
    assert torch.equal(v_meta[:, 3], expert_of_row[valid]), 'local expert does not match the pool block'
    routed = torch.stack([all_topk[r][t, s] for r, t, s in v_meta[:, :3].tolist()]) if len(v_meta) else v_meta[:, 0]
    assert torch.equal(routed, v_meta[:, 3] + rank * num_local), 'source does not route to this expert'
    keys = (v_meta[:, 0] * args.num_max_tokens_per_rank + v_meta[:, 1]) * num_topk + v_meta[:, 2]
    assert keys.unique().numel() == keys.numel(), 'a token-slot appears twice'
    dist_print(f' > rank {rank}: {int(valid.sum())} rows, BLOCK_M {block_m}, metadata OK')

    # FC2 input against the kernel's own L2 activation buffer (the ring covers the pool).
    pool_rows = valid.nonzero().squeeze(1)
    if buf.l2_acts.shape[0] >= num_rows and len(pool_rows):
        assert torch.equal(store.l2_acts[valid], buf.l2_acts.view(torch.uint8)[pool_rows]), \
            'stored FC2 codes differ from the L2 buffer'
        sf_block_m = (block_m + 127) // 128 * 128
        num_sf_ring_tokens = buf.l2_acts_sf.shape[0]
        base = buf.l2_acts_sf.data_ptr() - buf.buffer.data_ptr()
        idx = pool_rows % block_m
        sf_token = pool_rows // block_m * sf_block_m + (idx & ~127) + (idx & 31) * 4 + ((idx >> 5) & 3)
        groups = torch.arange(inter // GRAN_K, device='cuda')
        addr = base + (groups // 4)[None, :] * (num_sf_ring_tokens * 4) + sf_token[:, None] * 4 + (groups % 4)[None, :]
        ring_sf = buf.buffer.view(torch.uint8)[addr]
        assert torch.equal(store.l2_acts_sf[valid], ring_sf), 'stored FC2 scales differ from the L2 buffer'
        dist_print(f' > rank {rank}: FC2 input bytes == kernel L2 buffer')

    # Independent references on the dispatched input of every source rank.
    x_codes = all_gather_rows(buf.x.view(torch.uint8), num_tokens, group)
    x_sf = all_gather_rows(buf.x_sf.view(torch.uint8), num_tokens, group)
    x_scales = all_gather_rows(buf.x_scales, num_tokens, group)
    all_weights = all_gather_rows(topk_weights, num_tokens, group)
    if len(v_meta):
        src = [(r, t) for r, t in v_meta[:, :2].tolist()]
        xq = torch.stack([nvfp4_values(x_codes[r][t], x_sf[r][t]) for r, t in src])
        pts = torch.stack([x_scales[r][t] for r, t in src])
        w = torch.stack([all_weights[r][t, s] for r, t, s in v_meta[:, :3].tolist()])
        e = v_meta[:, 3]
        h1_ref = torch.empty((len(v_meta), 2 * inter), device='cuda')
        for expert in range(num_local):
            sel = (e == expert).nonzero().squeeze(1)
            if len(sel):
                # Rows [gate | up] of this expert's FC1, exact NVFP4 values
                w13 = nvfp4_values(l1_packed[expert].view(torch.uint8), l1_sf_values[expert])
                alpha = l1_alphas_local[expert].repeat_interleave(inter)
                h1_ref[sel] = (xq[sel] @ w13.t()) * pts[sel, None] * alpha
        h1 = store.l1_output[valid].float()
        rel = (h1 - h1_ref).norm() / h1_ref.norm()
        assert rel < 1e-2, f'FC1 output differs from the reference: rel-L2 {rel:.3e}'
        act_ref = swigluoai(h1, limit)
        act = store.activation[valid]
        act_err = ((act - act_ref).abs() / act_ref.abs().clamp(min=1e-3)).max()
        assert act_err < 1e-5, f'activation differs from swigluoai(FC1 output): {act_err:.3e}'
        codes_ref, sf_ref, scaled = nvfp4_requant(act * (w[:, None] * 16.0))
        sf_match = (store.l2_acts_sf[valid].view(torch.float8_e4m3fn).float() == sf_ref.float()).float().mean()
        b = store.l2_acts[valid].long()
        codes = torch.stack((b & 0xF, b >> 4), dim=-1).flatten(-2)
        code_match = (codes == codes_ref).float().mean()
        if not (sf_match > 0.999 and code_match > 0.999):
            bad = (codes != codes_ref).nonzero()[:8]
            sign_only = ((codes != codes_ref) & ((codes & 7) == (codes_ref & 7))).float().mean()
            examples = [(scaled[r, c].item(), codes[r, c].item(), codes_ref[r, c].item()) for r, c in bad.tolist()]
            raise AssertionError(f'FC2 input vs reference: scales {sf_match:.5f}, codes {code_match:.5f} '
                                 f'(sign-only mismatches {sign_only:.5f}); (scaled, kernel, reference): {examples}')
        dist_print(f' > rank {rank}: FC1 rel-L2 {rel:.2e}, activation max rel {act_err:.2e}, '
                   f'FC2 input scales {sf_match:.5f} / codes {code_match:.5f} equal to the reference')

    dist.barrier(group)
    dist_print('OK', once_in_node=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=1)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--num-tokens', type=int, default=700)
    parser.add_argument('--hidden', type=int, default=2048)
    parser.add_argument('--intermediate-hidden', type=int, default=1024)
    parser.add_argument('--num-experts', type=int, default=32)
    parser.add_argument('--num-topk', type=int, default=4)
    parser.add_argument('--activation-clamp', type=float, default=7.0)
    parser.add_argument('--layout', choices=('trtllm', 'megamoe'), default='trtllm')
    args = parser.parse_args()
    assert args.num_tokens <= args.num_max_tokens_per_rank
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
