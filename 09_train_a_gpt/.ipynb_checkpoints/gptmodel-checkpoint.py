import torch
import torch.nn as nn
from transformerblock import TransformerBlock
from transformerblock import LayerNorm
from transformerblock import GELU
from transformerblock import FeedForward

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        # token embedding 
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # voc_size x emb_bim

        # position embedding
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # context_size x emb_bim
        
        # dropout
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # stacked Transformer blocks
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        
        # layer normal
        self.final_norm = LayerNorm(cfg["emb_dim"])

        # output head
        self.out_head = nn.Linear(cfg["emb_dim"],cfg["vocab_size"],bias=False)
        
    def forward(self, in_idx):
        # Define the computational flow here
        # in_idx:  # in_idx contains input token IDs
        
        batch_size, seq_len = in_idx.shape #each forward/time, the input is a batch (batch_size, seq_len), 

        tok_embs = self.tok_emb(in_idx) # (batch_size, seq_len, emb_dim)

        # Positional embeddings
        pos_ids = torch.arange(seq_len) # [0, 1, 2...., seq_len-1] (context_size) : (context_size,)
        pos_embs = self.pos_emb(pos_ids) #(context_size/seq_len, emb_dim)

        # Combine embeddings
        x = tok_embs + pos_embs # (batch_size, seq_len, emb_dim)
        
        # Apply dropout
        x = self.drop_emb(x) # (batch_size, seq_len, emb_dim)
    
        # Transformer blocks
        x = self.trf_blocks(x)
    
        # Final normalization
        x = self.final_norm(x)
    
        # Vocabulary logits
        logits = self.out_head(x)
        # print("Logits shape:",logits.shape)
        
        return logits