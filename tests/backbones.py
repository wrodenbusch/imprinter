"""A tiny outside backbone for tests: one nanoGPT block, an untied head, its own init. It routes
the imprint's three hooks the way the contract requires (imprinter.api.backbone)."""
import torch
from torch import nn

from imprinter import api


class Tiny(nn.Module):
    def __init__(self, spec, imprint):
        super().__init__()
        from imprinter.nanogpt import Block, BlockConfig, LayerNorm
        g, c = spec.geometry, spec.corpus
        self.wte = nn.Embedding(c.vocab_size, g.n_embd)
        self.block = Block(BlockConfig(c.block_size, g.n_embd, g.n_head, g.bias, 0.0))
        self.ln = LayerNorm(g.n_embd, bias=g.bias)
        self.imprint = imprint
        self.head = nn.Linear(g.n_embd, c.vocab_size, bias=False)

    def forward(self, idx, targets=None, pos=None):
        t = idx.size(1)
        x = self.wte(idx)
        e = self.imprint.embed_sum(pos, t)
        if e is not None:
            x = x + e.to(x.dtype)
        x = self.ln(self.block(x, self.imprint.rotate(t, pos, idx.device), self.imprint.attn_bias(pos, t)))
        logits = self.head(x)
        loss = None if targets is None else nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        return torch.optim.AdamW(self.parameters(), lr=learning_rate, betas=betas,
                                 weight_decay=weight_decay)


@api.backbone(api=1, version=1)
def tiny(spec, imprint, **_):
    return Tiny(spec, imprint)


@api.backbone(api=1, version=1)
def loose(spec, imprint, **_):
    """Refused: it does not hold the imprint, so the imprint's parameters would never train."""
    return Tiny(spec, imprint).head


@api.backbone(api=1, version=1, mode="encoder")
def encoder(spec, imprint, **_):
    return Tiny(spec, imprint)
