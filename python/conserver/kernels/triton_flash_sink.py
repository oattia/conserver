"""Zero-padding Triton FlashAttention-2 forward and backward with Helmholtz sink and log-volume (`Ch10C`, `Ch11A`)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from conserver.kernels.triton_ops import HAS_TRITON, _cuda_device_ctx, tl, triton

if HAS_TRITON:

    @triton.jit
    def _flash_sink_fwd_kernel(
        Q,
        K,
        V,
        B_SINK,
        LV,
        VM,
        Out,
        PSink,
        LSE,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sv_b,
        sv_h,
        sv_t,
        so_b,
        so_h,
        so_t,
        sb_b,
        sb_h,
        sb_t,
        slv_b,
        slv_h,
        slv_t,
        svm_b,
        svm_h,
        svm_t,
        n_heads,
        n_m_tiles,
        t_q,
        t_k,
        scale,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        D_HI: tl.constexpr,
        D_LO: tl.constexpr,
        SPLIT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_LV: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        start_m = pid % n_m_tiles
        bh = pid // n_m_tiles
        b = bh // n_heads
        h = bh % n_heads

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        m_valid = offs_m < t_q

        q_base = Q + b * sq_b + h * sq_h
        if SPLIT_D:
            offs_hi = tl.arange(0, D_HI)
            offs_lo = D_HI + tl.arange(0, D_LO)
            q_hi = tl.load(q_base + offs_m[:, None] * sq_t + offs_hi[None, :], mask=m_valid[:, None], other=0.0)
            q_lo = tl.load(q_base + offs_m[:, None] * sq_t + offs_lo[None, :], mask=m_valid[:, None], other=0.0)
            acc_hi = tl.zeros([BLOCK_M, D_HI], dtype=tl.float32)
            acc_lo = tl.zeros([BLOCK_M, D_LO], dtype=tl.float32)
        else:
            offs_dk = tl.arange(0, BLOCK_DK)
            offs_dv = tl.arange(0, BLOCK_DV)
            q = tl.load(
                q_base + offs_m[:, None] * sq_t + offs_dk[None, :],
                mask=m_valid[:, None] & (offs_dk[None, :] < D_K),
                other=0.0,
            )
            acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

        b_val = tl.load(B_SINK + b * sb_b + h * sb_h + offs_m * sb_t, mask=m_valid, other=0.0).to(tl.float32)
        m_i = b_val
        l_i = tl.where(b_val == -float("inf"), 0.0, 1.0).to(tl.float32)

        end_n = tl.minimum(t_k, (start_m + 1) * BLOCK_M) if IS_CAUSAL else t_k
        k_base = K + b * sk_b + h * sk_h
        v_base = V + b * sv_b + h * sv_h

        for start_n in range(0, end_n, BLOCK_N):
            cols = start_n + offs_n
            col_valid = cols < t_k
            if HAS_MASK:
                vm = tl.load(VM + b * svm_b + h * svm_h + cols * svm_t, mask=col_valid, other=False).to(tl.int1)
                col_valid = col_valid & vm

            if SPLIT_D:
                k_hi = tl.load(k_base + cols[None, :] * sk_t + offs_hi[:, None], mask=col_valid[None, :], other=0.0)
                k_lo = tl.load(k_base + cols[None, :] * sk_t + offs_lo[:, None], mask=col_valid[None, :], other=0.0)
                qk = tl.dot(q_hi, k_hi, allow_tf32=ALLOW_TF32)
                qk = (tl.dot(q_lo, k_lo, acc=qk, allow_tf32=ALLOW_TF32) * scale).to(tl.float32)
            else:
                k = tl.load(
                    k_base + cols[None, :] * sk_t + offs_dk[:, None],
                    mask=(offs_dk[:, None] < D_K) & col_valid[None, :],
                    other=0.0,
                )
                qk = (tl.dot(q, k, allow_tf32=ALLOW_TF32) * scale).to(tl.float32)

            if HAS_LV:
                lv = tl.load(LV + b * slv_b + h * slv_h + cols * slv_t, mask=col_valid, other=0.0).to(tl.float32)
                qk = qk + lv[None, :]

            if IS_CAUSAL:
                pair_valid = (offs_m[:, None] >= cols[None, :]) & col_valid[None, :]
            else:
                pair_valid = col_valid[None, :]
            qk = tl.where(pair_valid, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.where(pair_valid, tl.exp(qk - safe_m_ij[:, None]), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_ij))
            l_i = l_i * alpha + tl.sum(p, axis=1)

            if SPLIT_D:
                acc_hi = (acc_hi * alpha[:, None]).to(tl.float32)
                acc_lo = (acc_lo * alpha[:, None]).to(tl.float32)
                p_cast = p.to(q_hi.dtype)
                v_hi = tl.load(v_base + cols[:, None] * sv_t + offs_hi[None, :], mask=col_valid[:, None], other=0.0)
                v_lo = tl.load(v_base + cols[:, None] * sv_t + offs_lo[None, :], mask=col_valid[:, None], other=0.0)
                acc_hi = tl.dot(p_cast, v_hi, acc=acc_hi, allow_tf32=ALLOW_TF32)
                acc_lo = tl.dot(p_cast, v_lo, acc=acc_lo, allow_tf32=ALLOW_TF32)
            else:
                acc = (acc * alpha[:, None]).to(tl.float32)
                v = tl.load(
                    v_base + cols[:, None] * sv_t + offs_dv[None, :],
                    mask=col_valid[:, None] & (offs_dv[None, :] < D_V),
                    other=0.0,
                )
                acc = tl.dot(p.to(v.dtype), v, acc=acc, allow_tf32=ALLOW_TF32)
            m_i = m_ij

        has_mass = l_i > 0.0
        safe_l = tl.where(has_mass, l_i, 1.0)
        inv_l = tl.where(has_mass, 1.0 / safe_l, 0.0)
        lse = tl.where(has_mass, m_i + tl.log(safe_l), -float("inf"))
        p_sink = tl.where(has_mass & (b_val != -float("inf")), tl.exp(b_val - lse), 0.0)

        row_off = bh * t_q + offs_m
        tl.store(LSE + row_off, lse, mask=m_valid)
        tl.store(PSink + row_off, p_sink, mask=m_valid)

        o_base = Out + b * so_b + h * so_h
        if SPLIT_D:
            acc_hi = acc_hi * inv_l[:, None]
            acc_lo = acc_lo * inv_l[:, None]
            tl.store(
                o_base + offs_m[:, None] * so_t + offs_hi[None, :],
                acc_hi.to(Out.dtype.element_ty),
                mask=m_valid[:, None],
            )
            tl.store(
                o_base + offs_m[:, None] * so_t + offs_lo[None, :],
                acc_lo.to(Out.dtype.element_ty),
                mask=m_valid[:, None],
            )
        else:
            acc = acc * inv_l[:, None]
            tl.store(
                o_base + offs_m[:, None] * so_t + offs_dv[None, :],
                acc.to(Out.dtype.element_ty),
                mask=m_valid[:, None] & (offs_dv[None, :] < D_V),
            )

    @triton.jit
    def _flash_sink_bwd_prep_kernel(
        Out,
        DO,
        PSink,
        DPSink,
        D_VEC,
        DB_FULL,
        so_b,
        so_h,
        so_t,
        sdo_b,
        sdo_h,
        sdo_t,
        sdp_b,
        sdp_h,
        sdp_t,
        n_heads,
        n_m_tiles,
        t_q,
        D_V: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HAS_DP_SINK: tl.constexpr,
        NEED_DB: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        start_m = pid % n_m_tiles
        bh = pid // n_m_tiles
        b = bh // n_heads
        h = bh % n_heads

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dv = tl.arange(0, BLOCK_DV)
        m_valid = offs_m < t_q
        mask_2d = m_valid[:, None] & (offs_dv[None, :] < D_V)

        o = tl.load(Out + b * so_b + h * so_h + offs_m[:, None] * so_t + offs_dv[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        do = tl.load(
            DO + b * sdo_b + h * sdo_h + offs_m[:, None] * sdo_t + offs_dv[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        dot_do_o = tl.sum(do * o, axis=1)

        row_off = bh * t_q + offs_m
        ps = tl.load(PSink + row_off, mask=m_valid, other=0.0).to(tl.float32)
        if HAS_DP_SINK:
            dp_s = tl.load(DPSink + b * sdp_b + h * sdp_h + offs_m * sdp_t, mask=m_valid, other=0.0).to(tl.float32)
        else:
            dp_s = tl.zeros([BLOCK_M], dtype=tl.float32)

        d_i = dot_do_o + dp_s * ps
        tl.store(D_VEC + row_off, d_i, mask=m_valid)
        if NEED_DB:
            db_i = ps * (dp_s - d_i)
            tl.store(DB_FULL + row_off, db_i, mask=m_valid)

    @triton.jit
    def _flash_sink_bwd_dkdv_kernel(
        Q,
        K,
        V,
        LV,
        VM,
        DO,
        LSE,
        D_VEC,
        DK,
        DV,
        DLV,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sv_b,
        sv_h,
        sv_t,
        slv_b,
        slv_h,
        slv_t,
        svm_b,
        svm_h,
        svm_t,
        sdo_b,
        sdo_h,
        sdo_t,
        sdk_b,
        sdk_h,
        sdk_t,
        sdv_b,
        sdv_h,
        sdv_t,
        n_heads,
        n_n_tiles,
        t_q,
        t_k,
        scale,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        D_HI: tl.constexpr,
        D_LO: tl.constexpr,
        SPLIT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_LV: tl.constexpr,
        HAS_MASK: tl.constexpr,
        NEED_DLV: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        start_n = (pid % n_n_tiles) * BLOCK_N
        bh = pid // n_n_tiles
        b = bh // n_heads
        h = bh % n_heads

        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        col_in_bounds = offs_n < t_k
        if HAS_MASK:
            vm = tl.load(VM + b * svm_b + h * svm_h + offs_n * svm_t, mask=col_in_bounds, other=False).to(tl.int1)
            col_valid = col_in_bounds & vm
        else:
            col_valid = col_in_bounds

        if HAS_LV:
            lv = tl.load(LV + b * slv_b + h * slv_h + offs_n * slv_t, mask=col_valid, other=0.0).to(tl.float32)

        k_base = K + b * sk_b + h * sk_h
        v_base = V + b * sv_b + h * sv_h
        if SPLIT_D:
            offs_hi = tl.arange(0, D_HI)
            offs_lo = D_HI + tl.arange(0, D_LO)
            k_hi = tl.load(k_base + offs_n[:, None] * sk_t + offs_hi[None, :], mask=col_valid[:, None], other=0.0)
            k_lo = tl.load(k_base + offs_n[:, None] * sk_t + offs_lo[None, :], mask=col_valid[:, None], other=0.0)
            v_hi = tl.load(v_base + offs_n[:, None] * sv_t + offs_hi[None, :], mask=col_valid[:, None], other=0.0)
            v_lo = tl.load(v_base + offs_n[:, None] * sv_t + offs_lo[None, :], mask=col_valid[:, None], other=0.0)
            dk_hi = tl.zeros([BLOCK_N, D_HI], dtype=tl.float32)
            dk_lo = tl.zeros([BLOCK_N, D_LO], dtype=tl.float32)
            dv_hi = tl.zeros([BLOCK_N, D_HI], dtype=tl.float32)
            dv_lo = tl.zeros([BLOCK_N, D_LO], dtype=tl.float32)
        else:
            offs_dk = tl.arange(0, BLOCK_DK)
            offs_dv = tl.arange(0, BLOCK_DV)
            k = tl.load(
                k_base + offs_n[:, None] * sk_t + offs_dk[None, :],
                mask=col_valid[:, None] & (offs_dk[None, :] < D_K),
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * sv_t + offs_dv[None, :],
                mask=col_valid[:, None] & (offs_dv[None, :] < D_V),
                other=0.0,
            )
            dk = tl.zeros([BLOCK_N, BLOCK_DK], dtype=tl.float32)
            dv = tl.zeros([BLOCK_N, BLOCK_DV], dtype=tl.float32)

        if NEED_DLV:
            dlv_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        q_base = Q + b * sq_b + h * sq_h
        do_base = DO + b * sdo_b + h * sdo_h
        start_m0 = (start_n // BLOCK_M) * BLOCK_M if IS_CAUSAL else 0

        for start_m in range(start_m0, t_q, BLOCK_M):
            rows = start_m + offs_m
            m_valid = rows < t_q
            if SPLIT_D:
                q_hi = tl.load(q_base + rows[:, None] * sq_t + offs_hi[None, :], mask=m_valid[:, None], other=0.0)
                q_lo = tl.load(q_base + rows[:, None] * sq_t + offs_lo[None, :], mask=m_valid[:, None], other=0.0)
                qk = tl.dot(q_hi, tl.trans(k_hi), allow_tf32=ALLOW_TF32)
                qk = (tl.dot(q_lo, tl.trans(k_lo), acc=qk, allow_tf32=ALLOW_TF32) * scale).to(tl.float32)
            else:
                q = tl.load(
                    q_base + rows[:, None] * sq_t + offs_dk[None, :],
                    mask=m_valid[:, None] & (offs_dk[None, :] < D_K),
                    other=0.0,
                )
                qk = (tl.dot(q, tl.trans(k), allow_tf32=ALLOW_TF32) * scale).to(tl.float32)

            if HAS_LV:
                qk = qk + lv[None, :]

            lse = tl.load(LSE + bh * t_q + rows, mask=m_valid, other=-float("inf"))
            safe_lse = tl.where(lse == -float("inf"), 0.0, lse)
            row_active = m_valid & (lse != -float("inf"))
            if IS_CAUSAL:
                pair_valid = (rows[:, None] >= offs_n[None, :]) & row_active[:, None] & col_valid[None, :]
            else:
                pair_valid = row_active[:, None] & col_valid[None, :]
            p = tl.where(pair_valid, tl.exp(qk - safe_lse[:, None]), 0.0)

            di = tl.load(D_VEC + bh * t_q + rows, mask=m_valid, other=0.0)
            if SPLIT_D:
                do_hi = tl.load(do_base + rows[:, None] * sdo_t + offs_hi[None, :], mask=m_valid[:, None], other=0.0)
                do_lo = tl.load(do_base + rows[:, None] * sdo_t + offs_lo[None, :], mask=m_valid[:, None], other=0.0)
                p_t = tl.trans(p.to(do_hi.dtype))
                dv_hi = tl.dot(p_t, do_hi, acc=dv_hi, allow_tf32=ALLOW_TF32)
                dv_lo = tl.dot(p_t, do_lo, acc=dv_lo, allow_tf32=ALLOW_TF32)
                dp = tl.dot(do_hi, tl.trans(v_hi), allow_tf32=ALLOW_TF32)
                dp = tl.dot(do_lo, tl.trans(v_lo), acc=dp, allow_tf32=ALLOW_TF32)
                ds_unscaled = p * (dp - di[:, None])
                if NEED_DLV:
                    dlv_acc += tl.sum(ds_unscaled, axis=0)
                ds_t = tl.trans((ds_unscaled * scale).to(q_hi.dtype))
                dk_hi = tl.dot(ds_t, q_hi, acc=dk_hi, allow_tf32=ALLOW_TF32)
                dk_lo = tl.dot(ds_t, q_lo, acc=dk_lo, allow_tf32=ALLOW_TF32)
            else:
                do = tl.load(
                    do_base + rows[:, None] * sdo_t + offs_dv[None, :],
                    mask=m_valid[:, None] & (offs_dv[None, :] < D_V),
                    other=0.0,
                )
                dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, allow_tf32=ALLOW_TF32)
                dp = tl.dot(do, tl.trans(v), allow_tf32=ALLOW_TF32)
                ds_unscaled = p * (dp - di[:, None])
                if NEED_DLV:
                    dlv_acc += tl.sum(ds_unscaled, axis=0)
                ds_t = tl.trans((ds_unscaled * scale).to(q.dtype))
                dk = tl.dot(ds_t, q, acc=dk, allow_tf32=ALLOW_TF32)

        dk_base = DK + b * sdk_b + h * sdk_h
        dv_base = DV + b * sdv_b + h * sdv_h
        if SPLIT_D:
            dk_hi = tl.where(col_valid[:, None], dk_hi, 0.0)
            dk_lo = tl.where(col_valid[:, None], dk_lo, 0.0)
            dv_hi = tl.where(col_valid[:, None], dv_hi, 0.0)
            dv_lo = tl.where(col_valid[:, None], dv_lo, 0.0)
            tl.store(
                dk_base + offs_n[:, None] * sdk_t + offs_hi[None, :],
                dk_hi.to(DK.dtype.element_ty),
                mask=col_in_bounds[:, None],
            )
            tl.store(
                dk_base + offs_n[:, None] * sdk_t + offs_lo[None, :],
                dk_lo.to(DK.dtype.element_ty),
                mask=col_in_bounds[:, None],
            )
            tl.store(
                dv_base + offs_n[:, None] * sdv_t + offs_hi[None, :],
                dv_hi.to(DV.dtype.element_ty),
                mask=col_in_bounds[:, None],
            )
            tl.store(
                dv_base + offs_n[:, None] * sdv_t + offs_lo[None, :],
                dv_lo.to(DV.dtype.element_ty),
                mask=col_in_bounds[:, None],
            )
        else:
            dk = tl.where(col_valid[:, None], dk, 0.0)
            dv = tl.where(col_valid[:, None], dv, 0.0)
            tl.store(
                dk_base + offs_n[:, None] * sdk_t + offs_dk[None, :],
                dk.to(DK.dtype.element_ty),
                mask=col_in_bounds[:, None] & (offs_dk[None, :] < D_K),
            )
            tl.store(
                dv_base + offs_n[:, None] * sdv_t + offs_dv[None, :],
                dv.to(DV.dtype.element_ty),
                mask=col_in_bounds[:, None] & (offs_dv[None, :] < D_V),
            )

        if NEED_DLV:
            dlv_acc = tl.where(col_valid, dlv_acc, 0.0)
            tl.store(DLV + bh * t_k + offs_n, dlv_acc, mask=col_in_bounds)

    @triton.jit
    def _flash_sink_bwd_dq_kernel(
        Q,
        K,
        V,
        LV,
        VM,
        DO,
        LSE,
        D_VEC,
        DQ,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sv_b,
        sv_h,
        sv_t,
        slv_b,
        slv_h,
        slv_t,
        svm_b,
        svm_h,
        svm_t,
        sdo_b,
        sdo_h,
        sdo_t,
        sdq_b,
        sdq_h,
        sdq_t,
        n_heads,
        n_m_tiles,
        t_q,
        t_k,
        scale,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        D_HI: tl.constexpr,
        D_LO: tl.constexpr,
        SPLIT_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_LV: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        start_m = pid % n_m_tiles
        bh = pid // n_m_tiles
        b = bh // n_heads
        h = bh % n_heads

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        m_valid = offs_m < t_q

        q_base = Q + b * sq_b + h * sq_h
        do_base = DO + b * sdo_b + h * sdo_h
        if SPLIT_D:
            offs_hi = tl.arange(0, D_HI)
            offs_lo = D_HI + tl.arange(0, D_LO)
            q_hi = tl.load(q_base + offs_m[:, None] * sq_t + offs_hi[None, :], mask=m_valid[:, None], other=0.0)
            q_lo = tl.load(q_base + offs_m[:, None] * sq_t + offs_lo[None, :], mask=m_valid[:, None], other=0.0)
            do_hi = tl.load(do_base + offs_m[:, None] * sdo_t + offs_hi[None, :], mask=m_valid[:, None], other=0.0)
            do_lo = tl.load(do_base + offs_m[:, None] * sdo_t + offs_lo[None, :], mask=m_valid[:, None], other=0.0)
            dq_hi = tl.zeros([BLOCK_M, D_HI], dtype=tl.float32)
            dq_lo = tl.zeros([BLOCK_M, D_LO], dtype=tl.float32)
        else:
            offs_dk = tl.arange(0, BLOCK_DK)
            offs_dv = tl.arange(0, BLOCK_DV)
            q = tl.load(
                q_base + offs_m[:, None] * sq_t + offs_dk[None, :],
                mask=m_valid[:, None] & (offs_dk[None, :] < D_K),
                other=0.0,
            )
            do = tl.load(
                do_base + offs_m[:, None] * sdo_t + offs_dv[None, :],
                mask=m_valid[:, None] & (offs_dv[None, :] < D_V),
                other=0.0,
            )
            dq = tl.zeros([BLOCK_M, BLOCK_DK], dtype=tl.float32)

        row_off = bh * t_q + offs_m
        lse = tl.load(LSE + row_off, mask=m_valid, other=-float("inf"))
        safe_lse = tl.where(lse == -float("inf"), 0.0, lse)
        row_active = m_valid & (lse != -float("inf"))
        di = tl.load(D_VEC + row_off, mask=m_valid, other=0.0)

        end_n = tl.minimum(t_k, (start_m + 1) * BLOCK_M) if IS_CAUSAL else t_k
        k_base = K + b * sk_b + h * sk_h
        v_base = V + b * sv_b + h * sv_h

        for start_n in range(0, end_n, BLOCK_N):
            cols = start_n + offs_n
            col_valid = cols < t_k
            if HAS_MASK:
                vm = tl.load(VM + b * svm_b + h * svm_h + cols * svm_t, mask=col_valid, other=False).to(tl.int1)
                col_valid = col_valid & vm

            if SPLIT_D:
                k_hi_t = tl.load(k_base + cols[None, :] * sk_t + offs_hi[:, None], mask=col_valid[None, :], other=0.0)
                k_lo_t = tl.load(k_base + cols[None, :] * sk_t + offs_lo[:, None], mask=col_valid[None, :], other=0.0)
                qk = tl.dot(q_hi, k_hi_t, allow_tf32=ALLOW_TF32)
                qk = (tl.dot(q_lo, k_lo_t, acc=qk, allow_tf32=ALLOW_TF32) * scale).to(tl.float32)
            else:
                k_t = tl.load(
                    k_base + cols[None, :] * sk_t + offs_dk[:, None],
                    mask=(offs_dk[:, None] < D_K) & col_valid[None, :],
                    other=0.0,
                )
                qk = (tl.dot(q, k_t, allow_tf32=ALLOW_TF32) * scale).to(tl.float32)

            if HAS_LV:
                lv = tl.load(LV + b * slv_b + h * slv_h + cols * slv_t, mask=col_valid, other=0.0).to(tl.float32)
                qk = qk + lv[None, :]

            if IS_CAUSAL:
                pair_valid = (offs_m[:, None] >= cols[None, :]) & row_active[:, None] & col_valid[None, :]
            else:
                pair_valid = row_active[:, None] & col_valid[None, :]
            p = tl.where(pair_valid, tl.exp(qk - safe_lse[:, None]), 0.0)

            if SPLIT_D:
                v_hi_t = tl.load(v_base + cols[None, :] * sv_t + offs_hi[:, None], mask=col_valid[None, :], other=0.0)
                v_lo_t = tl.load(v_base + cols[None, :] * sv_t + offs_lo[:, None], mask=col_valid[None, :], other=0.0)
                dp = tl.dot(do_hi, v_hi_t, allow_tf32=ALLOW_TF32)
                dp = tl.dot(do_lo, v_lo_t, acc=dp, allow_tf32=ALLOW_TF32)
                ds = (p * (dp - di[:, None]) * scale).to(q_hi.dtype)
                dq_hi = tl.dot(ds, tl.trans(k_hi_t), acc=dq_hi, allow_tf32=ALLOW_TF32)
                dq_lo = tl.dot(ds, tl.trans(k_lo_t), acc=dq_lo, allow_tf32=ALLOW_TF32)
            else:
                v_t = tl.load(
                    v_base + cols[None, :] * sv_t + offs_dv[:, None],
                    mask=(offs_dv[:, None] < D_V) & col_valid[None, :],
                    other=0.0,
                )
                dp = tl.dot(do, v_t, allow_tf32=ALLOW_TF32)
                ds = (p * (dp - di[:, None]) * scale).to(q.dtype)
                dq = tl.dot(ds, tl.trans(k_t), acc=dq, allow_tf32=ALLOW_TF32)

        dq_base = DQ + b * sdq_b + h * sdq_h
        if SPLIT_D:
            tl.store(
                dq_base + offs_m[:, None] * sdq_t + offs_hi[None, :],
                dq_hi.to(DQ.dtype.element_ty),
                mask=m_valid[:, None],
            )
            tl.store(
                dq_base + offs_m[:, None] * sdq_t + offs_lo[None, :],
                dq_lo.to(DQ.dtype.element_ty),
                mask=m_valid[:, None],
            )
        else:
            tl.store(
                dq_base + offs_m[:, None] * sdq_t + offs_dk[None, :],
                dq.to(DQ.dtype.element_ty),
                mask=m_valid[:, None] & (offs_dk[None, :] < D_K),
            )


def _kernel_tile_params(d_k: int, d_v: int, work_dt: torch.dtype) -> Tuple[bool, int, int, int, int, int, int, int, int]:
    max_d = max(d_k, d_v)
    split_d = False
    d_hi = 16
    d_lo = 16
    if d_k == d_v and d_k > 16:
        cand_hi = 1 << (d_k.bit_length() - 1)
        cand_lo = d_k - cand_hi
        if cand_lo >= 16 and (cand_lo & (cand_lo - 1)) == 0:
            split_d = True
            d_hi = cand_hi
            d_lo = cand_lo
    block_dk = max(16, 1 << (d_k - 1).bit_length())
    block_dv = max(16, 1 << (d_v - 1).bit_length())
    if work_dt in (torch.bfloat16, torch.float16) and max_d <= 128:
        block_m = 64
        block_n = 64
        num_warps = 4
        # Portable num_stages=1 when split_d=True avoids Triton sm_100 Blackwell MLIR pipeliner assertions
        num_stages = 1 if split_d else 3
    else:
        block_m = 32
        block_n = 32
        num_warps = 4
        num_stages = 1 if split_d else 2
    return split_d, d_hi, d_lo, block_dk, block_dv, block_m, block_n, num_warps, num_stages


def _view_sink_3d(b_sink: torch.Tensor, bsz: int, n_heads: int, t_q: int) -> torch.Tensor:
    bf = b_sink if b_sink.dtype == torch.float32 else b_sink.to(torch.float32)
    if bf.ndim == 1:
        return bf.view(1, -1, 1).expand(bsz, n_heads, t_q)
    if bf.ndim == 2:
        return bf.unsqueeze(-1).expand(bsz, n_heads, t_q)
    if bf.ndim == 3:
        return bf.expand(bsz, n_heads, t_q)
    return bf.squeeze(-1).expand(bsz, n_heads, t_q)


def _reduce_sink_grad(db_full: torch.Tensor, target_shape: torch.Size, target_dtype: torch.dtype) -> torch.Tensor:
    nd = len(target_shape)
    if nd == 1:
        g = db_full.sum(dim=(0, 2))
        if target_shape[0] == 1 and g.shape[0] > 1:
            g = g.sum(dim=0, keepdim=True)
        return g.to(target_dtype)
    if nd == 2:
        g = db_full.sum(dim=2)
    elif nd == 3:
        g = db_full
    else:
        g = db_full.unsqueeze(-1)
    for dim_idx, tgt_dim in enumerate(target_shape):
        if tgt_dim == 1 and g.shape[dim_idx] > 1:
            g = g.sum(dim=dim_idx, keepdim=True)
    return g.to(target_dtype)


def _view_lv_3d(log_vol: torch.Tensor, bsz: int, n_heads: int, t_k: int) -> torch.Tensor:
    lv = log_vol if log_vol.dtype == torch.float32 else log_vol.to(torch.float32)
    if lv.ndim == 2:
        return lv.unsqueeze(1).expand(bsz, n_heads, t_k)
    if lv.ndim == 3:
        return lv.expand(bsz, n_heads, t_k)
    return lv.squeeze(-2).expand(bsz, n_heads, t_k)


def _reduce_lv_grad(dlv_full: torch.Tensor, target_shape: torch.Size, target_dtype: torch.dtype) -> torch.Tensor:
    nd = len(target_shape)
    if nd == 2:
        g = dlv_full.sum(dim=1)
    elif nd == 3:
        g = dlv_full
    else:
        g = dlv_full.unsqueeze(2)
    for dim_idx, tgt_dim in enumerate(target_shape):
        if tgt_dim == 1 and g.shape[dim_idx] > 1:
            g = g.sum(dim=dim_idx, keepdim=True)
    return g.to(target_dtype)


def _view_mask_3d(valid_mask: torch.Tensor, bsz: int, n_heads: int, t_k: int) -> torch.Tensor:
    vm = valid_mask if valid_mask.dtype == torch.bool else valid_mask.to(torch.bool)
    if vm.ndim == 2:
        return vm.unsqueeze(1).expand(bsz, n_heads, t_k)
    if vm.ndim == 3:
        return vm.expand(bsz, n_heads, t_k)
    return vm.squeeze(-2).expand(bsz, n_heads, t_k)


def can_run_triton_flash_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_sink: torch.Tensor,
    log_vol: Optional[torch.Tensor],
    valid_mask: Optional[torch.Tensor],
) -> bool:
    if not (HAS_TRITON and q.is_cuda and k.is_cuda and v.is_cuda and b_sink.is_cuda):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if k.shape[:2] != q.shape[:2] or v.shape[:3] != k.shape[:3] or k.shape[3] != q.shape[3]:
        return False
    allowed_dt = (torch.bfloat16, torch.float16, torch.float32)
    if q.dtype not in allowed_dt or k.dtype not in allowed_dt or v.dtype not in allowed_dt:
        return False
    if min(q.shape[0], q.shape[1], q.shape[2], k.shape[2], q.shape[3], v.shape[3]) <= 0:
        return False
    if max(q.shape[3], v.shape[3]) > 256:
        return False
    if b_sink.ndim not in (1, 2, 3, 4) or (b_sink.ndim == 4 and b_sink.shape[-1] != 1):
        return False
    if b_sink.ndim == 1 and b_sink.shape[0] not in (1, q.shape[1]):
        return False
    if log_vol is not None:
        if not log_vol.is_cuda:
            return False
        if log_vol.ndim not in (2, 3, 4) or (log_vol.ndim == 4 and log_vol.shape[-2] != 1):
            return False
    if valid_mask is not None:
        if not valid_mask.is_cuda:
            return False
        if valid_mask.ndim not in (2, 3, 4) or (valid_mask.ndim == 4 and valid_mask.shape[-2] != 1):
            return False
    return True


class TritonFlashZeroValueSinkFn(torch.autograd.Function):
    """Zero-padding Triton FlashAttention-2 forward and backward with Helmholtz sink (`Ch10C`, `Ch11A`)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        b_sink: torch.Tensor,
        log_vol: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        is_causal: bool,
        eff_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        bsz, n_heads, t_q, d_k = q.shape
        t_k = k.shape[2]
        d_v = v.shape[3]

        if torch.float32 in (q.dtype, k.dtype, v.dtype) or q.dtype != k.dtype or q.dtype != v.dtype:
            work_dt = torch.float32
        else:
            work_dt = q.dtype

        qw = q if q.dtype == work_dt else q.to(work_dt)
        kw = k if k.dtype == work_dt else k.to(work_dt)
        vw = v if v.dtype == work_dt else v.to(work_dt)
        qw = qw if qw.stride(-1) == 1 else qw.contiguous()
        kw = kw if kw.stride(-1) == 1 else kw.contiguous()
        vw = vw if vw.stride(-1) == 1 else vw.contiguous()

        b_view = _view_sink_3d(b_sink, bsz, n_heads, t_q)
        has_lv = log_vol is not None
        has_mask = valid_mask is not None
        lv_view = _view_lv_3d(log_vol, bsz, n_heads, t_k) if has_lv else qw
        vm_view = _view_mask_3d(valid_mask, bsz, n_heads, t_k) if has_mask else qw
        slv = lv_view.stride()[:3] if has_lv else (0, 0, 0)
        svm = vm_view.stride()[:3] if has_mask else (0, 0, 0)

        out_phys = torch.empty((bsz, t_q, n_heads, d_v), dtype=work_dt, device=q.device)
        out = out_phys.transpose(1, 2)
        p_sink = torch.empty((bsz, n_heads, t_q), dtype=torch.float32, device=q.device)
        lse = torch.empty((bsz * n_heads, t_q), dtype=torch.float32, device=q.device)

        split_d, d_hi, d_lo, blk_dk, blk_dv, blk_m, blk_n, n_warps, n_stages = _kernel_tile_params(d_k, d_v, work_dt)
        allow_tf32 = work_dt != torch.float32

        n_m_tiles = triton.cdiv(t_q, blk_m)
        grid = (n_m_tiles * bsz * n_heads,)
        with _cuda_device_ctx(qw):
            _flash_sink_fwd_kernel[grid](
                qw,
                kw,
                vw,
                b_view,
                lv_view,
                vm_view,
                out,
                p_sink,
                lse,
                qw.stride(0),
                qw.stride(1),
                qw.stride(2),
                kw.stride(0),
                kw.stride(1),
                kw.stride(2),
                vw.stride(0),
                vw.stride(1),
                vw.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                b_view.stride(0),
                b_view.stride(1),
                b_view.stride(2),
                slv[0],
                slv[1],
                slv[2],
                svm[0],
                svm[1],
                svm[2],
                n_heads,
                n_m_tiles,
                t_q,
                t_k,
                eff_scale,
                D_K=d_k,
                D_V=d_v,
                BLOCK_DK=blk_dk,
                BLOCK_DV=blk_dv,
                D_HI=d_hi,
                D_LO=d_lo,
                SPLIT_D=split_d,
                BLOCK_M=blk_m,
                BLOCK_N=blk_n,
                IS_CAUSAL=is_causal,
                HAS_LV=has_lv,
                HAS_MASK=has_mask,
                ALLOW_TF32=allow_tf32,
                num_warps=n_warps,
                num_stages=n_stages,
            )

        extra_saved = []
        if has_lv:
            extra_saved.append(lv_view)
        if has_mask:
            extra_saved.append(vm_view)
        ctx.save_for_backward(qw, kw, vw, out, p_sink, lse, *extra_saved)
        ctx.has_lv = has_lv
        ctx.has_mask = has_mask
        ctx.is_causal = is_causal
        ctx.eff_scale = eff_scale
        ctx.work_dt = work_dt
        ctx.orig_dtypes = (q.dtype, k.dtype, v.dtype, b_sink.dtype, log_vol.dtype if has_lv else torch.float32)
        ctx.b_shape = b_sink.shape
        ctx.lv_shape = log_vol.shape if has_lv else torch.Size(())
        return (out if out.dtype == v.dtype else out.to(v.dtype)), p_sink

    @staticmethod
    def backward(ctx, grad_out: Optional[torch.Tensor], grad_p_sink: Optional[torch.Tensor]):
        if grad_out is None and grad_p_sink is None:
            return None, None, None, None, None, None, None, None

        saved = ctx.saved_tensors
        qw, kw, vw, out, p_sink, lse = saved[:6]
        idx = 6
        lv_view = saved[idx] if ctx.has_lv else qw
        if ctx.has_lv:
            idx += 1
        vm_view = saved[idx] if ctx.has_mask else qw
        slv = lv_view.stride()[:3] if ctx.has_lv else (0, 0, 0)
        svm = vm_view.stride()[:3] if ctx.has_mask else (0, 0, 0)

        bsz, n_heads, t_q, d_k = qw.shape
        t_k = kw.shape[2]
        d_v = vw.shape[3]
        work_dt = ctx.work_dt
        q_dt, k_dt, v_dt, b_dt, lv_dt = ctx.orig_dtypes

        if grad_out is None:
            dow = torch.zeros_like(out)
        else:
            dow = grad_out if grad_out.dtype == work_dt else grad_out.to(work_dt)
            dow = dow if dow.stride(-1) == 1 else dow.contiguous()

        has_dp = grad_p_sink is not None
        dp_view = grad_p_sink.expand(bsz, n_heads, t_q) if has_dp else p_sink
        sdp = dp_view.stride()[:3] if has_dp else (0, 0, 0)

        need_dq, need_dk, need_dv, need_db, need_dlv = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            ctx.has_lv and ctx.needs_input_grad[4],
        )

        split_d, d_hi, d_lo, blk_dk, blk_dv, blk_m, blk_n, n_warps, n_stages = _kernel_tile_params(d_k, d_v, work_dt)
        allow_tf32 = work_dt != torch.float32

        d_vec = torch.empty((bsz * n_heads, t_q), dtype=torch.float32, device=qw.device)
        db_full = torch.empty((bsz, n_heads, t_q), dtype=torch.float32, device=qw.device) if need_db else d_vec

        n_m_tiles = triton.cdiv(t_q, blk_m)
        prep_grid = (n_m_tiles * bsz * n_heads,)
        with _cuda_device_ctx(qw):
            _flash_sink_bwd_prep_kernel[prep_grid](
                out,
                dow,
                p_sink,
                dp_view,
                d_vec,
                db_full,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                dow.stride(0),
                dow.stride(1),
                dow.stride(2),
                sdp[0],
                sdp[1],
                sdp[2],
                n_heads,
                n_m_tiles,
                t_q,
                D_V=d_v,
                BLOCK_DV=blk_dv,
                BLOCK_M=blk_m,
                HAS_DP_SINK=has_dp,
                NEED_DB=need_db,
                num_warps=4,
            )
        db_sink = _reduce_sink_grad(db_full, ctx.b_shape, b_dt) if need_db else None

        dk = dv = dlv = None
        if need_dk or need_dv or need_dlv:
            dk_buf = torch.empty_like(kw, memory_format=torch.contiguous_format)
            dv_buf = torch.empty_like(vw, memory_format=torch.contiguous_format)
            dlv_full = torch.empty((bsz, n_heads, t_k), dtype=torch.float32, device=qw.device) if need_dlv else d_vec
            n_n_tiles = triton.cdiv(t_k, blk_n)
            dkdv_grid = (n_n_tiles * bsz * n_heads,)
            with _cuda_device_ctx(qw):
                _flash_sink_bwd_dkdv_kernel[dkdv_grid](
                    qw,
                    kw,
                    vw,
                    lv_view,
                    vm_view,
                    dow,
                    lse,
                    d_vec,
                    dk_buf,
                    dv_buf,
                    dlv_full,
                    qw.stride(0),
                    qw.stride(1),
                    qw.stride(2),
                    kw.stride(0),
                    kw.stride(1),
                    kw.stride(2),
                    vw.stride(0),
                    vw.stride(1),
                    vw.stride(2),
                    slv[0],
                    slv[1],
                    slv[2],
                    svm[0],
                    svm[1],
                    svm[2],
                    dow.stride(0),
                    dow.stride(1),
                    dow.stride(2),
                    dk_buf.stride(0),
                    dk_buf.stride(1),
                    dk_buf.stride(2),
                    dv_buf.stride(0),
                    dv_buf.stride(1),
                    dv_buf.stride(2),
                    n_heads,
                    n_n_tiles,
                    t_q,
                    t_k,
                    ctx.eff_scale,
                    D_K=d_k,
                    D_V=d_v,
                    BLOCK_DK=blk_dk,
                    BLOCK_DV=blk_dv,
                    D_HI=d_hi,
                    D_LO=d_lo,
                    SPLIT_D=split_d,
                    BLOCK_M=blk_m,
                    BLOCK_N=blk_n,
                    IS_CAUSAL=ctx.is_causal,
                    HAS_LV=ctx.has_lv,
                    HAS_MASK=ctx.has_mask,
                    NEED_DLV=need_dlv,
                    ALLOW_TF32=allow_tf32,
                    num_warps=n_warps,
                    num_stages=n_stages,
                )
            if need_dk:
                dk = dk_buf if dk_buf.dtype == k_dt else dk_buf.to(k_dt)
            if need_dv:
                dv = dv_buf if dv_buf.dtype == v_dt else dv_buf.to(v_dt)
            if need_dlv:
                dlv = _reduce_lv_grad(dlv_full, ctx.lv_shape, lv_dt)

        dq = None
        if need_dq:
            dq_buf = torch.empty_like(qw, memory_format=torch.contiguous_format)
            dq_grid = (n_m_tiles * bsz * n_heads,)
            with _cuda_device_ctx(qw):
                _flash_sink_bwd_dq_kernel[dq_grid](
                    qw,
                    kw,
                    vw,
                    lv_view,
                    vm_view,
                    dow,
                    lse,
                    d_vec,
                    dq_buf,
                    qw.stride(0),
                    qw.stride(1),
                    qw.stride(2),
                    kw.stride(0),
                    kw.stride(1),
                    kw.stride(2),
                    vw.stride(0),
                    vw.stride(1),
                    vw.stride(2),
                    slv[0],
                    slv[1],
                    slv[2],
                    svm[0],
                    svm[1],
                    svm[2],
                    dow.stride(0),
                    dow.stride(1),
                    dow.stride(2),
                    dq_buf.stride(0),
                    dq_buf.stride(1),
                    dq_buf.stride(2),
                    n_heads,
                    n_m_tiles,
                    t_q,
                    t_k,
                    ctx.eff_scale,
                    D_K=d_k,
                    D_V=d_v,
                    BLOCK_DK=blk_dk,
                    BLOCK_DV=blk_dv,
                    D_HI=d_hi,
                    D_LO=d_lo,
                    SPLIT_D=split_d,
                    BLOCK_M=blk_m,
                    BLOCK_N=blk_n,
                    IS_CAUSAL=ctx.is_causal,
                    HAS_LV=ctx.has_lv,
                    HAS_MASK=ctx.has_mask,
                    ALLOW_TF32=allow_tf32,
                    num_warps=n_warps,
                    num_stages=n_stages,
                )
            dq = dq_buf if dq_buf.dtype == q_dt else dq_buf.to(q_dt)

        return dq, dk, dv, db_sink, dlv, None, None, None
