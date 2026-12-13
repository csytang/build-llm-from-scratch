import torch
import torch.nn as nn
from multihead_attention import MultiHeadAttention
import math

class LayerNorm(nn.Module):
        def __init__(self, emb_dim):
            super().__init__()
            self.eps = 1e-5
            self.scale = nn.Parameter(torch.ones(emb_dim))
            self.shift = nn.Parameter(torch.zeros(emb_dim))

        def forward(self,x):
            mean = x.mean(dim=-1,keepdim=True)
            var = x.var(dim=-1,keepdim=True, unbiased=False)
            norm_x = (x-mean)/torch.sqrt(var+self.eps)
            return self.scale * norm_x+self.shift

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        return 0.5 * x * (1 + torch.tanh(
            math.sqrt(2 / math.pi) *
            (x + 0.044715 * x**3)
        ))
        
class FeedForward(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4*cfg["emb_dim"]),
            GELU(),
            nn.Linear(4*cfg["emb_dim"],cfg["emb_dim"])
        )

    def forward(self,x):
        return self.layers(x)

        
class TransformerBlock (nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in = cfg["emb_dim"],
            d_out = cfg["emb_dim"],
            context_length = cfg["context_length"],
            dropout = cfg["drop_rate"],
            num_heads = cfg["n_heads"],
            qkv_bias = cfg["qkv_bias"]
        )

        self.ff = FeedForward(cfg)
        self.layernorm1 = LayerNorm(cfg["emb_dim"])
        self.layernorm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self,x):
        shortcut = x
        # Stage 1: x_1 = x + Dropout (MHA(LN_1(x)))
        x = self.layernorm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x_1 = x+shortcut


        # Stage 2: x_2 = x_1 + Dropout (FFN(LN_2(x_1)))
        shortcut = x_1
        x_1 = self.layernorm2(x_1)
        x_1 = self.ff(x_1)
        x_1 = self.drop_shortcut(x_1)
        x_2 = x_1 + shortcut

        return x_2