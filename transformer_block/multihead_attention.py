import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length,
                 dropout=0.5, num_heads=2, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Q, K, V projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Output projection
        self.out_proj = nn.Linear(d_out, d_out)

        # Attention dropout
        self.dropout = nn.Dropout(dropout)

        # Register the causal mask
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal=1
            ).bool()
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        # Step 1: Compute Q, K, V
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Shape: [B, T, d_out]

       
        
        # Step 2: Split into multiple heads
        queries = queries.view(
            b, num_tokens, self.num_heads, self.head_dim
        )
        keys = keys.view(
            b, num_tokens, self.num_heads, self.head_dim
        )
        values = values.view(
            b, num_tokens, self.num_heads, self.head_dim
        )

        # Shape: [B, T, H, head_dim]

        # Transpose for parallel attention
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Shape: [B, H, T, head_dim]

        # Step 3: Compute attention scores
        attn_scores = queries @ keys.transpose(2, 3)

        # Shape: [B, H, T, T]

        # Step 4: Apply causal mask
        masked_scores = attn_scores.masked_fill(
            self.mask[:num_tokens, :num_tokens],
            float("-inf")
        )

        # Step 5: Apply scaled softmax
        attn_weights = torch.softmax(
            masked_scores / self.head_dim**0.5,
            dim=-1
        )


        # Step 6: Apply attention dropout
        dropout_weights = self.dropout(attn_weights)


        # Step 7: Compute context vectors
        context_vecs = dropout_weights @ values

        # Shape: [B, H, T, head_dim]

        # Step 8: Combine multiple heads
        context_vecs = context_vecs.transpose(1, 2)
        context_vecs = context_vecs.contiguous().view(
            b, num_tokens, self.d_out
        )

        # Shape: [B, T, d_out]

        # Step 9: Apply output projection
        context_vecs = self.out_proj(context_vecs)

        return context_vecs