"""nanoGPT's block stack, COPIED from topos-release/model.py:21-112 (LayerNorm through Block;
the brief's "21-118" runs on into GPTConfig, which is not copied) unchanged except for the
import of apply_rotary (from imprinter.sites.rotary, itself copied from rope_pos.py:1204-1230)
and the optional additive attention bias (IMPRINTER).
``BlockConfig`` carries the five fields the blocks read; topos passes its GPTConfig."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from imprinter.sites.rotary import apply_rotary


@dataclass
class BlockConfig:
    block_size: int
    n_embd: int
    n_head: int
    bias: bool
    dropout: float


class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, rot=None, bias=None, kv=None, rec=None, layer=0, qk=None,
                vs=None, qks=None):  # IMPRINTER
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # IMPRINTER: a span's keys and values supplied from outside, for measuring whether a
        # chunk's cache survives being reused at a different offset (docs/SPLICE-DESIGN.md).
        # Substituted BEFORE the rotation, which is the whole point: a cache cut here can be
        # re-rotated to any offset exactly, and one cut after the rotation cannot.
        if rec is not None:          # hand this layer's PRE-ROTATION k, v to the caller
            rec[layer] = (k.detach(), v.detach())
        if kv is not None and layer in kv:
            lo, hi, k_ext, v_ext = kv[layer]
            k = torch.cat([k[:, :, :lo], k_ext.to(k.dtype), k[:, :, hi:]], dim=2)
            v = torch.cat([v[:, :, :lo], v_ext.to(v.dtype), v[:, :, hi:]], dim=2)
        if rot is not None:  # TOPOS: rotary position on q and k (the rope arms)
            cos, sin = rot
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        # IMPRINTER: QK_SUM -- a learned vector added to q and/or k, AFTER the rotation so the
        # two routes stay independent and the four-term expansion in docs/{RULES,MEASURED,GUESSES}.md (site=qk_sum) is exactly
        # what the logit becomes. Folding the coordinate into q and k rather than into an N x N
        # logit matrix is what keeps the flash kernel below, which the bias route cannot.
        if qk is not None:
            aq, ak = qk
            if aq is not None:
                q = q + aq.to(q.dtype)
            if ak is not None:
                k = k + ak.to(k.dtype)
        # IMPRINTER: QK_SCALE -- a per-token factor on q and/or k, applied AFTER the additive
        # routes so the two compose predictably. Query-side alone is a per-token temperature
        # (it scales a whole logit row, changing attention's entropy but never its ordering);
        # both sides give an exact rank-1 multiplicative gate on the logits. Still fast-kernel:
        # nothing N x N is built.
        if qks is not None:
            fq, fk = qks
            if fq is not None:
                q = q * fq.to(q.dtype)
            if fk is not None:
                k = k * fk.to(k.dtype)
        # IMPRINTER: VALUE_SUM -- the only route that changes WHAT IS RETRIEVED rather than who
        # attends. The attention weights above are untouched; this colours what comes back.
        if vs is not None:
            v = v + vs.to(v.dtype)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            if bias is None:
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
            else:  # IMPRINTER: an additive logit bias; sdpa takes a float mask or is_causal, not both
                causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
                mask = bias.to(q.dtype).masked_fill(~causal, float('-inf'))
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0, is_causal=False)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if bias is not None:  # IMPRINTER: additive logit bias
                att = att + bias.to(att.dtype)
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, rot=None, bias=None, kv=None, rec=None, layer=0, qk=None,
                vs=None, qks=None, gate=None):  # IMPRINTER
        # IMPRINTER: RESIDUAL_GATE scales this block's CONTRIBUTION per token -- how loudly the
        # token speaks. Deliberately not the normalised input, which would scale what it reads
        # too and make the arm untestable. `gate` None leaves both adds exactly as they were.
        a = self.attn(self.ln_1(x), rot, bias, kv, rec, layer, qk, vs, qks)
        x = x + (a if gate is None else a * gate.to(a.dtype))
        m = self.mlp(self.ln_2(x))
        x = x + (m if gate is None else m * gate.to(m.dtype))
        return x
