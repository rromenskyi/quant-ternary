"""Plain PyTorch Dory 2.0 (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B), full sequences, no caches.

transformers has no Dory2 model. This one follows NVIDIA's vLLM branch and exists to feed GPTQ;
its perplexity is checked against our MLX port, which matches llama.cpp to KL 3e-5.
Module names equal the checkpoint's tensor names.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def lin(i, o, bias=False):
    return nn.Linear(i, o, bias=bias)


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(n)), eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class GDP(nn.Module):
    def __init__(self, c):
        super().__init__()
        H = c.hidden_size
        self.m, self.hv, self.dv = c.linear_num_householder, c.linear_num_value_heads, c.linear_value_head_dim
        self.hk, self.dk, self.kernel = c.linear_num_key_heads, c.linear_key_head_dim, c.linear_conv_kernel_dim
        m, vd, kd = self.m, self.hv * self.dv, self.hk * self.dk
        self.q_proj, self.k_proj, self.v_proj = lin(H, kd), lin(H, m * kd), lin(H, m * vd)
        self.z_proj, self.a_proj, self.b_proj = lin(H, vd), lin(H, self.hv), lin(H, m * self.hv)
        n = m * vd + (m + 1) * kd
        self.conv1d = nn.Conv1d(n, n, self.kernel, groups=n, bias=False)
        self.A_log, self.dt_bias = nn.Parameter(torch.zeros(self.hv)), nn.Parameter(torch.ones(self.hv))
        self.norm = RMSNorm(vd, c.rms_norm_eps)
        self.out_proj = lin(vd, H)

    def forward(self, x):
        B, T, _ = x.shape
        m, hv, dv, hk, dk = self.m, self.hv, self.dv, self.hk, self.dk
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1).transpose(1, 2)
        conv = F.silu(self.conv1d(F.pad(mixed, (self.kernel - 1, 0)))).transpose(1, 2).float()
        v, k, q = conv.split([m * hv * dv, m * hk * dk, hk * dk], -1)
        l2 = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)
        v = v.reshape(B, T, m, hv, dv)
        k = l2(k.reshape(B, T, m, hk, dk)).repeat_interleave(hv // hk, 3)
        q = l2(q.reshape(B, T, hk, dk)).repeat_interleave(hv // hk, 2) * dk**-0.5
        g = torch.exp(-self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float()))
        beta = torch.sigmoid(self.b_proj(x).float()).reshape(B, T, m, hv)
        S = x.new_zeros((B, hv, dv, dk), dtype=torch.float32)
        out = x.new_empty((B, T, hv, dv), dtype=torch.float32)
        for t in range(T):
            S = S * g[:, t, :, None, None]
            for j in range(m):
                kj = k[:, t, j]  # B, hv, dk
                err = (v[:, t, j] - (S @ kj[..., None])[..., 0]) * beta[:, t, j, :, None]
                S = S + err[..., None] * kj[:, :, None]
            out[:, t] = (S @ q[:, t, ..., None])[..., 0]
        y = (out.reshape(B, T, -1) * F.silu(self.z_proj(x).float())).reshape(B, T, hk, -1)
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.norm.eps)).reshape(B, T, -1) * self.norm.weight
        return self.out_proj(y.to(x.dtype))


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d, H = c.head_dim, c.hidden_size
        self.rep = c.num_attention_heads // c.num_key_value_heads
        self.q_proj = lin(H, c.num_attention_heads * self.d)
        self.k_proj, self.v_proj = (lin(H, c.num_key_value_heads * self.d) for _ in range(2))
        self.o_proj = lin(c.num_attention_heads * self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (p(x).reshape(B, T, -1, self.d).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        k, v = (t.repeat_interleave(self.rep, 1) for t in (k, v))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj, self.down_proj = lin(c.hidden_size, c.intermediate_size), lin(c.intermediate_size, c.hidden_size)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class LoopConditioning(nn.Module):
    def __init__(self, c):
        super().__init__()
        H, n, r = c.hidden_size, c.loop_conditioning_hidden_size, c.loop_adapter_rank
        self.gamma_head, self.beta_head, self.gate_head = (lin(n, H, True) for _ in range(3))
        self.up_proj, self.down_proj, self.adapter_gate = lin(r, H), lin(H, r), lin(n, r, True)


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        kind = c.layer_types[i]
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mixer = {"linear_attention": GDP, "full_attention": Attention, "mlp": MLP}[kind](c)
        if i >= c.n_input_layers:
            self.loop_conditioning = LoopConditioning(c)

    def forward(self, x, c=None):
        h = self.norm(x)
        if c is None:
            return x + self.mixer(h)
        lc = self.loop_conditioning
        h = (1 + lc.gamma_head(c)) * h + lc.beta_head(c)
        h = h + lc.up_proj(lc.adapter_gate(c) * lc.down_proj(h))
        return x + self.mixer(h) * (1 + lc.gate_head(c))


class Dory2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, H, n = c, c.hidden_size, c.loop_conditioning_hidden_size
        m = self.model = nn.Module()
        m.embed_tokens = nn.Embedding(c.vocab_size, H)
        m.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        m.norm_f = RMSNorm(H, c.rms_norm_eps)
        m.loop_conditioner = nn.Module()
        m.loop_conditioner.mlp = nn.Sequential(lin(2 * n, n, True), nn.SiLU(), lin(n, n, True))
        s = m.loop_seam = nn.Module()
        s.entry_norm = RMSNorm(H, c.rms_norm_eps)
        s.entry_gamma, s.entry_beta, s.exit_gate, s.input_mix = (lin(n, H, True) for _ in range(4))
        m.state_update = nn.Module()
        m.state_update.proj, m.state_update.base_alpha_raw = lin(H, H, True), nn.Parameter(torch.zeros(H))
        self.lm_head = lin(H, c.vocab_size)

    def condition(self, progress, budget):
        w, half = self.model.loop_conditioner.mlp[0].weight, self.c.loop_conditioning_hidden_size // 2
        f = torch.exp(-math.log(100.0) * torch.arange(half, device=w.device).float() / half) * 100
        e = lambda v: torch.cat([torch.cos(v * f), torch.sin(v * f)])
        return self.model.loop_conditioner.mlp(torch.cat([e(progress), e(budget)]).to(w.dtype))

    def forward(self, ids, loops):
        m, c = self.model, self.c
        lo, hi = c.n_input_layers, c.n_input_layers + c.n_recurrent_layers
        budget = min(loops, c.loop_conditioning_max_loops) / c.loop_conditioning_max_loops
        h = m.embed_tokens(ids)
        for l in m.layers[:lo]:
            h = l(h)
        input_h = state = h
        for t in range(loops):
            cond, s = self.condition((t + 1) / loops, budget), m.loop_seam
            x = loop_input = state + input_h
            if t:
                x = (1 + s.entry_gamma(cond)) * s.entry_norm(x) + s.entry_beta(cond) + s.input_mix(cond) * input_h
            for l in m.layers[lo:hi]:
                x = l(x, cond)
            beta = torch.sigmoid(m.state_update.proj(loop_input)) * F.softplus(m.state_update.base_alpha_raw)
            state = state + (s.exit_gate(cond) + (t == 0)) * beta * (x - state)
        cond = self.condition(1.0, budget)
        for l in m.layers[hi:]:
            state = l(state, cond)
        return self.lm_head(m.norm_f(state))


def load_dory2(path, device="cuda", dtype=torch.bfloat16):
    cfg = SimpleNamespace(**json.loads((Path(path) / "config.json").read_text()))
    with torch.device("meta"):
        model = Dory2(cfg)
    sd = {}
    for f in sorted(Path(path).glob("model*.safetensors")):
        sd.update(load_file(f, device=device))
    model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True)
    return model.eval().requires_grad_(False), cfg
