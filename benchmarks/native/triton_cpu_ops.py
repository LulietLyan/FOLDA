"""Triton-CPU kernels adapted from triton-lang/triton-cpu v3.8.0 tutorials.

Matmul and softmax follow python/tutorials/cpu/03-matrix-multiplication.py and
02-fused-softmax.py. RMSNorm follows the forward structure of
05-layer-norm.py. MIT, upstream tutorials.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

THREADS = 1
BLOCK_M = 8
BLOCK_N = 32
BLOCK_K = 8
GROUP_M = 8


@triton.jit
def matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr, USE_BLOCK_POINTERS: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    block_offset_m = pid_m * BLOCK_SIZE_M
    block_offset_n = pid_n * BLOCK_SIZE_N
    a_tile_ptr = tl.make_block_ptr(
        base=a_ptr, shape=(M, K), strides=(stride_am, stride_ak),
        offsets=(block_offset_m, 0), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
        order=(1, 0))
    b_tile_ptr = tl.make_block_ptr(
        base=b_ptr, shape=(K, N), strides=(stride_bk, stride_bn),
        offsets=(0, block_offset_n), block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N),
        order=(1, 0))
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        accumulator = tl.dot(tl.load(a_tile_ptr), tl.load(b_tile_ptr),
                             accumulator, out_dtype=tl.float32)
        a_tile_ptr = tl.advance(a_tile_ptr, [0, BLOCK_SIZE_K])
        b_tile_ptr = tl.advance(b_tile_ptr, [BLOCK_SIZE_K, 0])
    c_tile_ptr = tl.make_block_ptr(
        base=c_ptr, shape=(M, N), strides=(stride_cm, stride_cn),
        offsets=(block_offset_m, block_offset_n),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N), order=(1, 0))
    tl.store(c_tile_ptr, accumulator)


@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride,
                   n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    row = tl.load(row_start_ptr + col_offsets, mask=col_offsets < n_cols, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    softmax_output = numerator / tl.sum(numerator, axis=0)
    tl.store(output_ptr + row_idx * output_row_stride + col_offsets,
             softmax_output, mask=col_offsets < n_cols)


@triton.jit
def rmsnorm_kernel(x_ptr, y_ptr, w_ptr, stride, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr += row * stride
    y_ptr += row * stride
    cols = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_SIZE):
        idx = off + cols
        val = tl.load(x_ptr + idx, mask=idx < n_cols, other=0.0).to(tl.float32)
        total += val * val
    scale = 1 / tl.sqrt(tl.sum(total, axis=0) / n_cols + eps)
    for off in range(0, n_cols, BLOCK_SIZE):
        idx = off + cols
        mask = idx < n_cols
        val = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(w_ptr + idx, mask=mask, other=0.0)
        tl.store(y_ptr + idx, val * scale * weight, mask=mask)


@triton.jit
def pointwise_kernel(x_ptr, y_ptr, o_ptr, n, KIND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if KIND == 0:
        out = x * tl.sigmoid(x)
    elif KIND == 1:
        out = tl.sigmoid(x)
    elif KIND == 2:
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        out = x * y
    else:
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        out = x + y
    tl.store(o_ptr + offs, out, mask=mask)


def _pad(n, block):
    return (block - n % block) % block


def matmul(a, b):
    a = a.contiguous()
    b = b.contiguous()
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError("matmul shape")
    pad_m, pad_k, pad_n = _pad(m, BLOCK_M), _pad(k, BLOCK_K), _pad(n, BLOCK_N)
    if pad_m or pad_k or pad_n:
        ap = a.new_zeros((m + pad_m, k + pad_k))
        bp = b.new_zeros((k + pad_k, n + pad_n))
        ap[:m, :k] = a
        bp[:k, :n] = b
        a, b = ap, bp
        m, k, n = a.shape[0], a.shape[1], b.shape[1]
    c = a.new_empty((m, n))
    grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
    matmul_kernel[grid](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_SIZE_M=BLOCK_M, BLOCK_SIZE_N=BLOCK_N, BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_M, USE_BLOCK_POINTERS=True, num_cpu_threads=THREADS)
    return c[:m - pad_m, :n - pad_n] if pad_m or pad_n else c


def linear(x, op):
    y = matmul(x, op.weight.T.contiguous())
    if op.bias is not None:
        y = y + op.bias
    return y


def softmax(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    softmax_kernel[(n_rows,)](
        y, x, x.stride(0), y.stride(0), n_cols,
        BLOCK_SIZE=block, num_cpu_threads=THREADS)
    return y


def rmsnorm(x, weight, eps=1e-5):
    x = x.contiguous()
    y = torch.empty_like(x)
    m, n = x.shape
    # Column loop keeps a 1024-wide tile equivalent to a full-row tile.
    block = min(1024, triton.next_power_of_2(n))
    rmsnorm_kernel[(m,)](
        x, y, weight.contiguous(), x.stride(0), n, eps,
        BLOCK_SIZE=block, num_cpu_threads=THREADS)
    return y


def pointwise(x, kind, y=None):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    block = 1024
    pointwise_kernel[(triton.cdiv(n, block),)](
        x.view(-1),
        (y.contiguous().view(-1) if y is not None else x.view(-1)),
        out.view(-1), n, KIND=kind, BLOCK=block, num_cpu_threads=THREADS)
    return out


def heads(x, ops):
    return torch.cat([linear(x, op) for op in ops], 1)


def attend(q, k, v, heads_n, kv_heads, dim):
    rep = heads_n // kv_heads
    scale = dim ** -0.5
    out = []
    for h in range(heads_n):
        qh = q[:, h * dim:(h + 1) * dim]
        kh = k[:, (h // rep) * dim:(h // rep + 1) * dim]
        vh = v[:, (h // rep) * dim:(h // rep + 1) * dim]
        score = matmul(qh, kh.T.contiguous()) * scale
        out.append(matmul(softmax(score), vh))
    return torch.cat(out, 1)


def run(name, module, x):
    triton.runtime.driver.set_active_to_cpu()
    if name == "GQA":
        return _gqa(module, x, False)
    if name == "QKNorm":
        return _gqa(module, x, True)
    if name == "RMSNorm":
        return linear(rmsnorm(x, module.norm.weight), module.proj)
    if name == "LoRA":
        return _lora(module, x)
    if name == "GatedMLP":
        return _gated(module, x)
    if name == "nTrans":
        h = x + _gqa(module.attn, rmsnorm(x, module.n1.weight), False)
        return h + _gated(module.mlp, rmsnorm(h, module.n2.weight))
    if name == "SwiGLU":
        return pointwise(pointwise(linear(x, module.gate), 0), 2, linear(x, module.up))
    if name == "GLU":
        return pointwise(linear(x, module.val), 2, pointwise(linear(x, module.gate), 1))
    if name == "FFN residual":
        return pointwise(x, 3, _gated(module.inner, x))
    if name == "LoRA-MLP":
        gate = pointwise(_lora(module.gate, x), 0)
        up = _lora(module.up, x)
        return _lora(module.down, pointwise(gate, 2, up))
    if name == "GQA residual":
        return pointwise(x, 3, _gqa(module.inner, x, False))
    if name == "QKNorm residual":
        return pointwise(x, 3, _gqa(module.inner, x, True))
    raise ValueError(name)


def _gqa(module, x, qk_norm):
    q = heads(x, module.q.ops)
    k = heads(x, module.k.ops)
    v = heads(x, module.v.ops)
    if qk_norm:
        q = rmsnorm(q, module.qn.weight)
        k = rmsnorm(k, module.kn.weight)
    return linear(attend(q, k, v, 32, 8, 128), module.o)


def _lora(module, x):
    return pointwise(linear(x, module.base), 3, linear(linear(x, module.down), module.up))


def _gated(module, x):
    hidden = pointwise(pointwise(linear(x, module.gate), 0), 2, linear(x, module.up))
    return linear(hidden, module.down)
