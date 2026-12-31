"""
Fused OpenAI Triton Chunkwise WY Gated DeltaNet (Negative Householder Eigenvalues beta in (0, 2))
and Fused dCaAP Activation for Glypton-Dendron-H2 (CUDA & ROCm portable, zero CUDA-C++ lock-in).

Implements the exact 3-stage decomposition (forward + exact analytic backward):
  Stage 1 (100% parallel across B*H*NC chunks): Exact unit-lower-triangular inversion A = L^{-1}
          in SRAM via 16x16 block decomposition (zero Neumann truncation, exact for beta -> 2),
          producing U_val = A @ (beta * v) and W_key = A @ (beta * exp(g) * k).
  Stage 2 (single fused Triton kernel over c=0..NC-1): Keeps recurrent state S in SRAM registers
          across the entire sequence (eliminating Python chunk loops and global state round-trips).
  Stage 3 (100% parallel across B*H*NC chunks): Fused intra-chunk + inter-chunk causal output.

Falls back transparently to the exact vectorized 3-stage PyTorch autograd implementation on CPU
or when Triton is unavailable, enabling bit-level mathematical verification on any machine.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/Windows fallback
    triton = None
    tl = None
    HAS_TRITON = False


# =============================================================================
# 1. Exact Vectorized 3-Stage Reference (Forward + Analytic Backward, CPU/GPU)
# =============================================================================


def _pad_to_chunk(x: torch.Tensor, chunk_size: int, dim: int) -> Tuple[torch.Tensor, int]:
    T = x.shape[dim]
    rem = T % chunk_size
    if rem == 0:
        return x, 0
    pad = chunk_size - rem
    pad_spec = [0] * (2 * x.ndim)
    rev_dim = x.ndim - 1 - dim
    pad_spec[2 * rev_dim + 1] = pad
    return F.pad(x, pad_spec), pad


def _stage1_prepare_chunks_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    log_lam: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Parallel Stage 1 across all (B, H, NC) chunks simultaneously (no Python loop over chunks).
    Inputs have shape (B, H, NC, C, dh) for k, v and (B, H, NC, C) for log_lam, beta.
    Returns (A_inv, g, g_end, U_val, W_key, D_strict).
    """
    B, H, NC, C, dh = k.shape
    device = k.device
    g = torch.cumsum(log_lam, dim=-1)  # (B, H, NC, C)
    g_end = g[..., -1]  # (B, H, NC)

    tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    D_strict = torch.where(tril_strict, torch.exp(diff), torch.zeros_like(diff))

    kk = torch.matmul(k, k.transpose(-1, -2))  # (B, H, NC, C, C)
    eye = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, 1, C, C)
    L = eye + beta.unsqueeze(-1) * (D_strict * kk)

    # Exact inverse A = L^{-1} via batched unit-lower-triangular solve_triangular
    A_inv = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False, unitriangular=True)

    exp_g = torch.exp(g)
    rhs_v = beta.unsqueeze(-1) * v
    rhs_k = (beta * exp_g).unsqueeze(-1) * k
    U_val = torch.matmul(A_inv, rhs_v)
    W_key = torch.matmul(A_inv, rhs_k)
    return A_inv, g, g_end, U_val, W_key, D_strict


def _stage1_backward_torch(
    dU_val: torch.Tensor,
    dW_key: torch.Tensor,
    A_inv: torch.Tensor,
    U_val: torch.Tensor,
    W_key: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    D_strict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact parallel backward through Stage 1 across all (B, H, NC) chunks simultaneously.
    Returns (dk_stage1, dv_stage1, dbeta_stage1, dg_stage1).
    """
    C = k.shape[-2]
    device = k.device
    exp_g = torch.exp(g)

    # sol = A_inv @ rhs -> d_rhs = A_inv^T @ d_sol; dL = -(d_rhs @ sol^T) masked strictly lower
    AT = A_inv.transpose(-1, -2)
    d_rhs_v = torch.matmul(AT, dU_val)
    d_rhs_k = torch.matmul(AT, dW_key)

    dL_full = -(torch.matmul(d_rhs_v, U_val.transpose(-1, -2)) + torch.matmul(d_rhs_k, W_key.transpose(-1, -2)))
    tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
    dL = torch.where(tril_strict, dL_full, torch.zeros_like(dL_full))

    # Gradients from rhs_v = beta * v and rhs_k = (beta * exp_g) * k
    dv = beta.unsqueeze(-1) * d_rhs_v
    dk_rhs = (beta * exp_g).unsqueeze(-1) * d_rhs_k
    dbeta_rhs = (d_rhs_v * v).sum(dim=-1) + (d_rhs_k * (exp_g.unsqueeze(-1) * k)).sum(dim=-1)
    dg_rhs = (d_rhs_k * ((beta * exp_g).unsqueeze(-1) * k)).sum(dim=-1)

    # Gradients from L_{ij} = 1_{i>j} * beta_i * D_strict_{ij} * <k_i, k_j>
    kk = torch.matmul(k, k.transpose(-1, -2))
    M = dL * beta.unsqueeze(-1) * D_strict  # strictly lower
    dk_L = torch.matmul(M + M.transpose(-1, -2), k)
    dbeta_L = (dL * D_strict * kk).sum(dim=-1)

    L_off = beta.unsqueeze(-1) * D_strict * kk
    dL_L = dL * L_off
    dg_L = dL_L.sum(dim=-1) - dL_L.sum(dim=-2)

    return dk_rhs + dk_L, dv, dbeta_rhs + dbeta_L, dg_rhs + dg_L


class _ExactThreeStageWYFn(torch.autograd.Function):
    """Exact 3-stage chunkwise WY forward + analytic backward (PyTorch reference & Triton engine)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_lam: torch.Tensor,
        beta: torch.Tensor,
        init_state: Optional[torch.Tensor],
        chunk_size: int,
        use_triton: bool,
        use_ieee: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, T, dh = q.shape
        device = q.device
        orig_dtype = q.dtype

        with torch.amp.autocast(device_type=device.type, enabled=False):
            qf, pad = _pad_to_chunk(q.float(), chunk_size, dim=2)
            kf, _ = _pad_to_chunk(k.float(), chunk_size, dim=2)
            vf, _ = _pad_to_chunk(v.float(), chunk_size, dim=2)
            ll_raw = log_lam.float().clamp(-6.0, -1e-6)
            bf_raw = beta.float().clamp(0.0, 1.999)
            llf, _ = _pad_to_chunk(ll_raw, chunk_size, dim=2)
            bf, _ = _pad_to_chunk(bf_raw, chunk_size, dim=2)
            if pad > 0:
                llf[:, :, T:] = 0.0
                bf[:, :, T:] = 0.0

            T_pad = qf.shape[2]
            NC = T_pad // chunk_size
            qc = qf.view(B, H, NC, chunk_size, dh).contiguous()
            kc = kf.view(B, H, NC, chunk_size, dh).contiguous()
            vc = vf.view(B, H, NC, chunk_size, dh).contiguous()
            llc = llf.view(B, H, NC, chunk_size).contiguous()
            bc = bf.view(B, H, NC, chunk_size).contiguous()

            S0 = (
                torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
                if init_state is None
                else init_state.float().contiguous()
            )

            run_triton = (
                use_triton
                and HAS_TRITON
                and device.type == "cuda"
                and chunk_size == 64
                and (dh in (32, 64, 128))
            )

            if run_triton:
                A_inv, g, g_end, U_val, W_key, D_strict = _stage1_prepare_chunks_triton(kc, vc, llc, bc, use_ieee=use_ieee)
                H_all, U_all, S_final = _stage2_state_scan_fwd_triton(W_key, U_val, kc, g, g_end, S0, use_ieee=use_ieee)
                O_chunks = _stage3_output_fwd_triton(qc, kc, H_all, U_all, g, use_ieee=use_ieee)
            else:
                A_inv, g, g_end, U_val, W_key, D_strict = _stage1_prepare_chunks_torch(kc, vc, llc, bc)
                H_all = torch.empty(B, H, NC, dh, dh, device=device, dtype=torch.float32)
                U_all = torch.empty(B, H, NC, chunk_size, dh, device=device, dtype=torch.float32)
                S = S0
                for c in range(NC):
                    H_all[:, :, c] = S
                    U_c = U_val[:, :, c] - torch.matmul(W_key[:, :, c], S.transpose(-1, -2))
                    U_all[:, :, c] = U_c
                    d_end = torch.exp((g_end[:, :, c].unsqueeze(-1) - g[:, :, c]).clamp(max=0.0))
                    S = torch.exp(g_end[:, :, c]).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
                        (U_c * d_end.unsqueeze(-1)).transpose(-1, -2), kc[:, :, c]
                    )
                S_final = S

                tril_inc = torch.tril(torch.ones(chunk_size, chunk_size, device=device, dtype=torch.bool), diagonal=0)
                diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
                D_inc = torch.where(tril_inc, torch.exp(diff), torch.zeros_like(diff))
                term0 = torch.exp(g).unsqueeze(-1) * torch.matmul(qc, H_all.transpose(-1, -2))
                term1 = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * D_inc, U_all)
                O_chunks = term0 + term1

            O_out = O_chunks.view(B, H, T_pad, dh)[:, :, :T, :].to(orig_dtype)
        ctx.save_for_backward(qc, kc, vc, bc, g, g_end, A_inv, U_val, W_key, D_strict, H_all, U_all, log_lam, beta)
        ctx.meta = (B, H, T, T_pad, NC, chunk_size, dh, orig_dtype, run_triton, use_ieee, init_state is not None)
        return O_out, S_final

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_S_final: Optional[torch.Tensor]):
        qc, kc, vc, bc, g, g_end, A_inv, U_val, W_key, D_strict, H_all, U_all, log_lam_orig, beta_orig = ctx.saved_tensors
        B, H, T, T_pad, NC, C, dh, orig_dtype, run_triton, use_ieee, has_init = ctx.meta
        device = qc.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            dO_f, _ = _pad_to_chunk(grad_out.float(), C, dim=2)
            if T_pad > T:
                dO_f[:, :, T:, :] = 0.0
            dO = dO_f.view(B, H, NC, C, dh).contiguous()

            dS_end = (
                torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
                if grad_S_final is None
                else grad_S_final.float().contiguous()
            )

            # Stage 3 Backward (100% parallel across all B*H*NC chunks!)
            tril_inc = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
            diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            D_inc = torch.where(tril_inc, torch.exp(diff), torch.zeros_like(diff))
            exp_g = torch.exp(g)

            dO_scaled = dO * exp_g.unsqueeze(-1)
            dP_raw = torch.matmul(dO, U_all.transpose(-1, -2))
            dP = dP_raw * D_inc
            QK = torch.matmul(qc, kc.transpose(-1, -2))
            P = QK * D_inc

            dq = torch.matmul(dO_scaled, H_all) + torch.matmul(dP, kc)
            dU_from_O = torch.matmul(P.transpose(-1, -2), dO)
            dK_from_O = torch.matmul(dP.transpose(-1, -2), qc)

            term0 = exp_g.unsqueeze(-1) * torch.matmul(qc, H_all.transpose(-1, -2))
            dP_P = dP_raw * P
            dg_from_O = (dO * term0).sum(dim=-1) + dP_P.sum(dim=-1) - dP_P.sum(dim=-2)

            # Stage 2 Backward (reverse scan over chunks c = NC-1 .. 0)
            if run_triton:
                dU_val, dW_key, dK_from_S, dg_from_S, dg_end_S, dS0 = _stage2_state_scan_bwd_triton(
                    H_all, U_all, W_key, kc, qc, dO, dU_from_O, g, g_end, dS_end, use_ieee=use_ieee
                )
            else:
                dU_val = torch.empty_like(U_val)
                dW_key = torch.empty_like(W_key)
                dK_from_S = torch.empty_like(kc)
                dg_from_S = torch.empty_like(g)
                dg_end_S = torch.empty_like(g_end)
                dS = dS_end
                for c in range(NC - 1, -1, -1):
                    S_c = H_all[:, :, c]
                    U_c = U_all[:, :, c]
                    W_c = W_key[:, :, c]
                    K_c = kc[:, :, c]
                    Q_c = qc[:, :, c]
                    dO_sc_c = dO_scaled[:, :, c]
                    d_end_c = torch.exp((g_end[:, :, c].unsqueeze(-1) - g[:, :, c]).clamp(max=0.0))

                    K_dST = torch.matmul(K_c, dS.transpose(-1, -2))
                    dU_c = dU_from_O[:, :, c] + K_dST * d_end_c.unsqueeze(-1)
                    dU_val[:, :, c] = dU_c
                    dW_key[:, :, c] = -torch.matmul(dU_c, S_c)
                    dK_from_S[:, :, c] = torch.matmul(U_c * d_end_c.unsqueeze(-1), dS)

                    s_term = (S_c * dS).sum(dim=(-1, -2)) * torch.exp(g_end[:, :, c])
                    u_kd_dot = (U_c * (K_dST * d_end_c.unsqueeze(-1))).sum(dim=-1)
                    dg_end_S[:, :, c] = s_term + u_kd_dot.sum(dim=-1)
                    dg_from_S[:, :, c] = -u_kd_dot

                    dS_from_O = torch.matmul(dO_sc_c.transpose(-1, -2), Q_c)
                    dS = torch.exp(g_end[:, :, c]).unsqueeze(-1).unsqueeze(-1) * dS + dS_from_O - torch.matmul(
                        dU_c.transpose(-1, -2), W_c
                    )
                dS0 = dS

            # Stage 1 Backward (100% parallel across all B*H*NC chunks!)
            dk_s1, dv_s1, dbeta_s1, dg_s1 = _stage1_backward_torch(
                dU_val, dW_key, A_inv, U_val, W_key, kc, vc, g, bc, D_strict
            )

            dk = dK_from_O + dK_from_S + dk_s1
            dv = dv_s1
            dbeta = dbeta_s1
            dg_total = dg_from_O + dg_from_S + dg_s1
            dg_total[..., -1] = dg_total[..., -1] + dg_end_S

            dlog_lam = torch.flip(torch.cumsum(torch.flip(dg_total, dims=[-1]), dim=-1), dims=[-1])

            dq_out = dq.view(B, H, T_pad, dh)[:, :, :T, :].to(orig_dtype)
            dk_out = dk.view(B, H, T_pad, dh)[:, :, :T, :].to(orig_dtype)
            dv_out = dv.view(B, H, T_pad, dh)[:, :, :T, :].to(orig_dtype)
            dll_out = dlog_lam.view(B, H, T_pad)[:, :, :T]
            db_out = dbeta.view(B, H, T_pad)[:, :, :T]

            ll_mask = (log_lam_orig.float() > -6.0) & (log_lam_orig.float() < -1e-6)
            b_mask = (beta_orig.float() > 0.0) & (beta_orig.float() < 1.999)
            dll_out = torch.where(ll_mask, dll_out, torch.zeros_like(dll_out)).to(log_lam_orig.dtype)
            db_out = torch.where(b_mask, db_out, torch.zeros_like(db_out)).to(beta_orig.dtype)
            dS0_out = dS0.to(orig_dtype) if has_init else None

        return dq_out, dk_out, dv_out, dll_out, db_out, dS0_out, None, None, None


# =============================================================================
# 2. Pure OpenAI Triton Kernels (CUDA & ROCm Portable, Chunk Size = 64)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _triton_inv_16x16_diag_kernel(
        L_ptr,
        M_ptr,
        stride_m,
        stride_r,
        stride_c,
    ):
        """Exact 16x16 unit-lower-triangular inversion 100% in registers (zero races, exact for beta -> 2)."""
        pid = tl.program_id(0)
        chunk_id = pid // 4
        blk_id = pid % 4
        base_off = chunk_id * stride_m + (blk_id * 16) * stride_r + (blk_id * 16) * stride_c

        offs = tl.arange(0, 16)
        M = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)

        # Row-by-row exact forward substitution entirely in registers (15 tiny steps, bounded entries)
        for i in range(1, 16):
            l_row = tl.load(L_ptr + base_off + i * stride_r + offs * stride_c)
            l_row = tl.where(offs < i, l_row, 0.0)
            a_row = -tl.sum(l_row[:, None] * M, axis=0)
            a_row = tl.where(offs == i, 1.0, tl.where(offs < i, a_row, 0.0))
            M = tl.where(offs[:, None] == i, a_row[None, :], M)

        tl.store(M_ptr + pid * 256 + offs[:, None] * 16 + offs[None, :], M)

    @triton.jit
    def _triton_merge_64x64_inv_kernel(
        L_ptr,
        M_ptr,
        A_ptr,
        stride_m,
        stride_r,
        stride_c,
        USE_IEEE: tl.constexpr,
    ):
        """Exact 4x4 block merge assembling full 64x64 A = L^{-1} from exact 16x16 diagonal inverses."""
        cid = tl.program_id(0)
        o = tl.arange(0, 16)
        off2d = o[:, None] * stride_r + o[None, :] * stride_c
        m2d = o[:, None] * 16 + o[None, :]
        L_base = L_ptr + cid * stride_m
        A_base = A_ptr + cid * stride_m
        M_base = M_ptr + (cid * 4) * 256
        prec: tl.constexpr = "ieee" if USE_IEEE else "tf32"

        M00 = tl.load(M_base + 0 * 256 + m2d)
        M11 = tl.load(M_base + 1 * 256 + m2d)
        M22 = tl.load(M_base + 2 * 256 + m2d)
        M33 = tl.load(M_base + 3 * 256 + m2d)

        L10 = tl.load(L_base + 16 * stride_r + 0 * stride_c + off2d)
        L20 = tl.load(L_base + 32 * stride_r + 0 * stride_c + off2d)
        L21 = tl.load(L_base + 32 * stride_r + 16 * stride_c + off2d)
        L30 = tl.load(L_base + 48 * stride_r + 0 * stride_c + off2d)
        L31 = tl.load(L_base + 48 * stride_r + 16 * stride_c + off2d)
        L32 = tl.load(L_base + 48 * stride_r + 32 * stride_c + off2d)

        A10 = -tl.dot(M11, tl.dot(L10, M00, input_precision=prec), input_precision=prec)
        A21 = -tl.dot(M22, tl.dot(L21, M11, input_precision=prec), input_precision=prec)
        A32 = -tl.dot(M33, tl.dot(L32, M22, input_precision=prec), input_precision=prec)

        A20 = -tl.dot(
            M22,
            tl.dot(L20, M00, input_precision=prec) + tl.dot(L21, A10, input_precision=prec),
            input_precision=prec,
        )
        A31 = -tl.dot(
            M33,
            tl.dot(L31, M11, input_precision=prec) + tl.dot(L32, A21, input_precision=prec),
            input_precision=prec,
        )
        A30 = -tl.dot(
            M33,
            tl.dot(L30, M00, input_precision=prec)
            + tl.dot(L31, A10, input_precision=prec)
            + tl.dot(L32, A20, input_precision=prec),
            input_precision=prec,
        )

        # Store diagonal + lower blocks (A is pre-zeroed so upper blocks remain 0)
        tl.store(A_base + 0 * stride_r + 0 * stride_c + off2d, M00)
        tl.store(A_base + 16 * stride_r + 16 * stride_c + off2d, M11)
        tl.store(A_base + 32 * stride_r + 32 * stride_c + off2d, M22)
        tl.store(A_base + 48 * stride_r + 48 * stride_c + off2d, M33)
        tl.store(A_base + 16 * stride_r + 0 * stride_c + off2d, A10)
        tl.store(A_base + 32 * stride_r + 16 * stride_c + off2d, A21)
        tl.store(A_base + 48 * stride_r + 32 * stride_c + off2d, A32)
        tl.store(A_base + 32 * stride_r + 0 * stride_c + off2d, A20)
        tl.store(A_base + 48 * stride_r + 16 * stride_c + off2d, A31)
        tl.store(A_base + 48 * stride_r + 0 * stride_c + off2d, A30)

    @triton.jit
    def _triton_state_scan_fwd_kernel(
        W_ptr,
        Uval_ptr,
        K_ptr,
        G_ptr,
        Gend_ptr,
        S0_ptr,
        Hall_ptr,
        Uall_ptr,
        Sfin_ptr,
        NC,
        stride_bh_w,
        stride_c_w,
        stride_t_w,
        stride_d_w,
        stride_bh_g,
        stride_c_g,
        stride_bh_s,
        stride_c_h,
        BLOCK_C: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Single-launch fused SRAM state recurrence across ALL NC chunks."""
        bh = tl.program_id(0)
        vb = tl.program_id(1)
        offs_t = tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, DH)
        offs_v = vb * BLOCK_V + tl.arange(0, BLOCK_V)
        prec: tl.constexpr = "ieee" if USE_IEEE else "tf32"

        # Load initial state slice S of shape (BLOCK_V, DH) into registers
        s_off = bh * stride_bh_s + offs_v[:, None] * DH + offs_k[None, :]
        S = tl.load(S0_ptr + s_off)

        for c in range(0, NC):
            # Save pre-chunk state S into H_all[bh, c]
            h_off = bh * (NC * stride_c_h) + c * stride_c_h + offs_v[:, None] * DH + offs_k[None, :]
            tl.store(Hall_ptr + h_off, S)

            w_base = bh * stride_bh_w + c * stride_c_w
            W_c = tl.load(W_ptr + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w)
            Uval_c = tl.load(Uval_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w)
            K_c = tl.load(K_ptr + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w)

            g_c = tl.load(G_ptr + bh * stride_bh_g + c * stride_c_g + offs_t)
            g_end = tl.load(Gend_ptr + bh * NC + c)

            # U_c = U_val_c - W_c @ S^T  -> (BLOCK_C, BLOCK_V)
            U_c = Uval_c - tl.dot(W_c, tl.trans(S), input_precision=prec)
            tl.store(Uall_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w, U_c)

            d_end = tl.exp(tl.minimum(g_end - g_c, 0.0))
            U_scaled = U_c * d_end[:, None]
            S = tl.exp(g_end) * S + tl.dot(tl.trans(U_scaled), K_c, input_precision=prec)

        tl.store(Sfin_ptr + s_off, S)

    @triton.jit
    def _triton_chunk_output_fwd_kernel(
        Q_ptr,
        K_ptr,
        Hall_ptr,
        Uall_ptr,
        G_ptr,
        O_ptr,
        stride_m_qk,
        stride_t_qk,
        stride_d_qk,
        stride_m_h,
        stride_m_g,
        BLOCK_C: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """100% parallel fused chunk output over all B*H*NC chunks."""
        m = tl.program_id(0)
        vb = tl.program_id(1)
        offs_t = tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, DH)
        offs_v = vb * BLOCK_V + tl.arange(0, BLOCK_V)
        prec: tl.constexpr = "ieee" if USE_IEEE else "tf32"

        q_base = m * stride_m_qk
        Q_c = tl.load(Q_ptr + q_base + offs_t[:, None] * stride_t_qk + offs_k[None, :] * stride_d_qk)
        K_c = tl.load(K_ptr + q_base + offs_t[:, None] * stride_t_qk + offs_k[None, :] * stride_d_qk)
        U_c = tl.load(Uall_ptr + q_base + offs_t[:, None] * stride_t_qk + offs_v[None, :] * stride_d_qk)
        S_c = tl.load(Hall_ptr + m * stride_m_h + offs_v[:, None] * DH + offs_k[None, :])
        g_c = tl.load(G_ptr + m * stride_m_g + offs_t)

        qk = tl.dot(Q_c, tl.trans(K_c), input_precision=prec)
        diff = tl.minimum(g_c[:, None] - g_c[None, :], 0.0)
        mask = offs_t[:, None] >= offs_t[None, :]
        qk_dec = tl.where(mask, qk * tl.exp(diff), 0.0)

        term0 = tl.exp(g_c)[:, None] * tl.dot(Q_c, tl.trans(S_c), input_precision=prec)
        term1 = tl.dot(qk_dec, U_c, input_precision=prec)
        tl.store(O_ptr + q_base + offs_t[:, None] * stride_t_qk + offs_v[None, :] * stride_d_qk, term0 + term1)

    @triton.jit
    def _triton_state_scan_bwd_kernel(
        Hall_ptr,
        Uall_ptr,
        W_ptr,
        K_ptr,
        Q_ptr,
        dO_ptr,
        dUfromO_ptr,
        G_ptr,
        Gend_ptr,
        dSend_ptr,
        dUval_ptr,
        dW_part_ptr,
        dK_part_ptr,
        dgS_part_ptr,
        dgEnd_part_ptr,
        dS0_ptr,
        NC,
        BH_TOTAL,
        stride_bh_w,
        stride_c_w,
        stride_t_w,
        stride_d_w,
        stride_bh_g,
        stride_c_g,
        stride_bh_s,
        stride_c_h,
        BLOCK_C: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Single-launch fused SRAM reverse scan for exact Stage-2 backward gradients (zero atomics)."""
        bh = tl.program_id(0)
        vb = tl.program_id(1)
        offs_t = tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, DH)
        offs_v = vb * BLOCK_V + tl.arange(0, BLOCK_V)
        prec: tl.constexpr = "ieee" if USE_IEEE else "tf32"

        s_off = bh * stride_bh_s + offs_v[:, None] * DH + offs_k[None, :]
        dS = tl.load(dSend_ptr + s_off)

        part_w_base_vb = vb * (BH_TOTAL * stride_bh_w)
        part_g_base_vb = vb * (BH_TOTAL * stride_bh_g)
        part_ge_base_vb = vb * (BH_TOTAL * NC)

        for step in range(0, NC):
            c = NC - 1 - step
            h_off = bh * (NC * stride_c_h) + c * stride_c_h + offs_v[:, None] * DH + offs_k[None, :]
            w_base = bh * stride_bh_w + c * stride_c_w

            g_c = tl.load(G_ptr + bh * stride_bh_g + c * stride_c_g + offs_t)
            g_end = tl.load(Gend_ptr + bh * NC + c)
            d_end = tl.exp(tl.minimum(g_end - g_c, 0.0))

            # 1. Load K_c and dUo_c first (reduces live SRAM footprint)
            K_c = tl.load(K_ptr + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w)
            K_dST = tl.dot(K_c, tl.trans(dS), input_precision=prec)
            dUo_c = tl.load(dUfromO_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w)
            dU_c = dUo_c + K_dST * d_end[:, None]
            tl.store(dUval_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w, dU_c)

            # 2. Load U_c and S_c for dK, dW, dg_S, dg_end
            U_c = tl.load(Uall_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w)
            dK_c = tl.dot(U_c * d_end[:, None], dS, input_precision=prec)
            tl.store(dK_part_ptr + part_w_base_vb + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w, dK_c)
            u_kd_dot = tl.sum(U_c * (K_dST * d_end[:, None]), axis=1)
            tl.store(dgS_part_ptr + part_g_base_vb + bh * stride_bh_g + c * stride_c_g + offs_t, -u_kd_dot)

            S_c = tl.load(Hall_ptr + h_off)
            dW_c = -tl.dot(dU_c, S_c, input_precision=prec)
            tl.store(dW_part_ptr + part_w_base_vb + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w, dW_c)
            s_term = tl.sum(S_c * dS) * tl.exp(g_end)
            tl.store(dgEnd_part_ptr + part_ge_base_vb + bh * NC + c, s_term + tl.sum(u_kd_dot))

            # 3. Load Q_c and dO_c only for dS_from_O
            Q_c = tl.load(Q_ptr + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w)
            dO_c = tl.load(dO_ptr + w_base + offs_t[:, None] * stride_t_w + offs_v[None, :] * stride_d_w)
            dO_scaled = dO_c * tl.exp(g_c)[:, None]
            dS_from_O = tl.dot(tl.trans(dO_scaled), Q_c, input_precision=prec)

            # 4. Load W_c last for state adjoint update
            W_c = tl.load(W_ptr + w_base + offs_t[:, None] * stride_t_w + offs_k[None, :] * stride_d_w)
            dS = tl.exp(g_end) * dS + dS_from_O - tl.dot(tl.trans(dU_c), W_c, input_precision=prec)

        tl.store(dS0_ptr + s_off, dS)

    @triton.jit
    def _triton_dcaap_fwd_kernel(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.minimum(tl.maximum(x, -12.0), 12.0)
        # tanh(z) = (1 - exp(-2|z|)) / (1 + exp(-2|z|)) * sign(z) for numerical stability
        abs_z = tl.abs(z)
        e2 = tl.exp(-2.0 * abs_z)
        th = tl.where(z >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
        y = th + 0.25 * z * tl.exp(-0.5 * z * z)
        tl.store(Y_ptr + offs, y, mask=mask)

    @triton.jit
    def _triton_dcaap_bwd_kernel(X_ptr, dY_ptr, dX_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        in_range = (x > -12.0) & (x < 12.0)
        z = tl.minimum(tl.maximum(x, -12.0), 12.0)
        abs_z = tl.abs(z)
        e2 = tl.exp(-2.0 * abs_z)
        th = tl.where(z >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
        sech2 = 1.0 - th * th
        deriv = sech2 + 0.25 * (1.0 - z * z) * tl.exp(-0.5 * z * z)
        dx = tl.where(in_range, dy * deriv, 0.0)
        tl.store(dX_ptr + offs, dx, mask=mask)


def _stage1_prepare_chunks_triton(
    k: torch.Tensor,
    v: torch.Tensor,
    log_lam: torch.Tensor,
    beta: torch.Tensor,
    use_ieee: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, NC, C, dh = k.shape
    assert C == 64
    device = k.device
    g = torch.cumsum(log_lam, dim=-1).contiguous()
    g_end = g[..., -1].contiguous()

    tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    D_strict = torch.where(tril_strict, torch.exp(diff), torch.zeros_like(diff))

    kk = torch.matmul(k, k.transpose(-1, -2))
    eye = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, 1, C, C)
    L = (eye + beta.unsqueeze(-1) * (D_strict * kk)).contiguous()

    M_chunks = B * H * NC
    L_flat = L.view(M_chunks, 64, 64)
    M_diag = torch.empty((M_chunks * 4, 16, 16), device=device, dtype=torch.float32)
    A_flat = torch.zeros_like(L_flat)

    _triton_inv_16x16_diag_kernel[(M_chunks * 4,)](
        L_flat, M_diag, L_flat.stride(0), L_flat.stride(1), L_flat.stride(2)
    )
    _triton_merge_64x64_inv_kernel[(M_chunks,)](
        L_flat, M_diag, A_flat, L_flat.stride(0), L_flat.stride(1), L_flat.stride(2), USE_IEEE=use_ieee
    )
    A_inv = A_flat.view(B, H, NC, 64, 64)

    exp_g = torch.exp(g)
    U_val = torch.matmul(A_inv, beta.unsqueeze(-1) * v).contiguous()
    W_key = torch.matmul(A_inv, (beta * exp_g).unsqueeze(-1) * k).contiguous()
    return A_inv, g, g_end, U_val, W_key, D_strict


def _stage2_state_scan_fwd_triton(
    W_key: torch.Tensor,
    U_val: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    g_end: torch.Tensor,
    S0: torch.Tensor,
    use_ieee: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, NC, C, dh = k.shape
    BH = B * H
    BLOCK_V = 32 if dh >= 32 else dh
    n_vb = dh // BLOCK_V

    W_f = W_key.contiguous().view(BH, NC, C, dh)
    Uv_f = U_val.contiguous().view(BH, NC, C, dh)
    K_f = k.contiguous().view(BH, NC, C, dh)
    g_f = g.contiguous().view(BH, NC, C)
    ge_f = g_end.contiguous().view(BH, NC)
    S0_f = S0.contiguous().view(BH, dh, dh)

    H_all = torch.empty((BH, NC, dh, dh), device=k.device, dtype=torch.float32)
    U_all = torch.empty_like(Uv_f)
    S_final = torch.empty_like(S0_f)

    _triton_state_scan_fwd_kernel[(BH, n_vb)](
        W_f, Uv_f, K_f, g_f, ge_f, S0_f, H_all, U_all, S_final,
        NC,
        W_f.stride(0), W_f.stride(1), W_f.stride(2), W_f.stride(3),
        g_f.stride(0), g_f.stride(1),
        S0_f.stride(0), H_all.stride(1),
        BLOCK_C=C, DH=dh, BLOCK_V=BLOCK_V, USE_IEEE=use_ieee,
        num_warps=4, num_stages=1,
    )
    return H_all.view(B, H, NC, dh, dh), U_all.view(B, H, NC, C, dh), S_final.view(B, H, dh, dh)


def _stage3_output_fwd_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    H_all: torch.Tensor,
    U_all: torch.Tensor,
    g: torch.Tensor,
    use_ieee: bool = True,
) -> torch.Tensor:
    B, H, NC, C, dh = q.shape
    M = B * H * NC
    BLOCK_V = 32 if dh >= 32 else dh
    n_vb = dh // BLOCK_V

    Q_f = q.contiguous().view(M, C, dh)
    K_f = k.contiguous().view(M, C, dh)
    H_f = H_all.contiguous().view(M, dh, dh)
    U_f = U_all.contiguous().view(M, C, dh)
    g_f = g.contiguous().view(M, C)
    O_f = torch.empty_like(Q_f)

    _triton_chunk_output_fwd_kernel[(M, n_vb)](
        Q_f, K_f, H_f, U_f, g_f, O_f,
        Q_f.stride(0), Q_f.stride(1), Q_f.stride(2),
        H_f.stride(0), g_f.stride(0),
        BLOCK_C=C, DH=dh, BLOCK_V=BLOCK_V, USE_IEEE=use_ieee,
        num_warps=4, num_stages=1,
    )
    return O_f.view(B, H, NC, C, dh)


def _stage2_state_scan_bwd_triton(
    H_all: torch.Tensor,
    U_all: torch.Tensor,
    W_key: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    dO: torch.Tensor,
    dU_from_O: torch.Tensor,
    g: torch.Tensor,
    g_end: torch.Tensor,
    dS_end: torch.Tensor,
    use_ieee: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, NC, C, dh = k.shape
    BH = B * H
    BLOCK_V = 32 if dh >= 32 else dh
    n_vb = dh // BLOCK_V

    H_f = H_all.contiguous().view(BH, NC, dh, dh)
    U_f = U_all.contiguous().view(BH, NC, C, dh)
    W_f = W_key.contiguous().view(BH, NC, C, dh)
    K_f = k.contiguous().view(BH, NC, C, dh)
    Q_f = q.contiguous().view(BH, NC, C, dh)
    dO_f = dO.contiguous().view(BH, NC, C, dh)
    dUo_f = dU_from_O.contiguous().view(BH, NC, C, dh)
    g_f = g.contiguous().view(BH, NC, C)
    ge_f = g_end.contiguous().view(BH, NC)
    dSe_f = dS_end.contiguous().view(BH, dh, dh)

    dUval = torch.empty_like(U_f)
    dW_part = torch.empty((n_vb, BH, NC, C, dh), device=k.device, dtype=torch.float32)
    dK_part = torch.empty((n_vb, BH, NC, C, dh), device=k.device, dtype=torch.float32)
    dgS_part = torch.empty((n_vb, BH, NC, C), device=k.device, dtype=torch.float32)
    dgEnd_part = torch.empty((n_vb, BH, NC), device=k.device, dtype=torch.float32)
    dS0 = torch.empty_like(dSe_f)

    _triton_state_scan_bwd_kernel[(BH, n_vb)](
        H_f, U_f, W_f, K_f, Q_f, dO_f, dUo_f, g_f, ge_f, dSe_f,
        dUval, dW_part, dK_part, dgS_part, dgEnd_part, dS0,
        NC, BH,
        W_f.stride(0), W_f.stride(1), W_f.stride(2), W_f.stride(3),
        g_f.stride(0), g_f.stride(1),
        dSe_f.stride(0), H_f.stride(1),
        BLOCK_C=C, DH=dh, BLOCK_V=BLOCK_V, USE_IEEE=use_ieee,
        num_warps=4, num_stages=1,
    )
    return (
        dUval.view(B, H, NC, C, dh),
        dW_part.sum(dim=0).view(B, H, NC, C, dh),
        dK_part.sum(dim=0).view(B, H, NC, C, dh),
        dgS_part.sum(dim=0).view(B, H, NC, C),
        dgEnd_part.sum(dim=0).view(B, H, NC),
        dS0.view(B, H, dh, dh),
    )


class _TritonDcaapFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        y = torch.empty_like(x_c, dtype=torch.float32)
        n = x_c.numel()
        _triton_dcaap_fwd_kernel[(triton.cdiv(n, 1024),)](x_c, y, n, BLOCK=1024)
        ctx.save_for_backward(x_c)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c, dtype=torch.float32)
        n = x_c.numel()
        _triton_dcaap_bwd_kernel[(triton.cdiv(n, 1024),)](x_c, dy_c, dx, n, BLOCK=1024)
        return dx.to(grad_out.dtype)


# =============================================================================
# 3. Public Entrypoints
# =============================================================================


def triton_dcaap(z: torch.Tensor) -> torch.Tensor:
    """Fused OpenAI Triton dCaAP(z) = tanh(z) + 0.25*z*exp(-z^2/2) with PyTorch fallback."""
    if HAS_TRITON and z.is_cuda:
        return _TritonDcaapFn.apply(z)
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + 0.25 * zc * torch.exp(-0.5 * zc * zc)


def fused_wy_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_lam: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    init_state: Optional[torch.Tensor] = None,
    use_triton: bool = True,
    use_ieee: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused 3-stage WY Gated DeltaNet supporting negative Householder eigenvalues beta in (0, 2).
    Uses OpenAI Triton SRAM kernels when on CUDA/ROCm with chunk_size=64 and dh in {32, 64, 128},
    and exact vectorized 3-stage PyTorch autograd otherwise.
    """
    return _ExactThreeStageWYFn.apply(q, k, v, log_lam, beta, init_state, chunk_size, use_triton, use_ieee)
