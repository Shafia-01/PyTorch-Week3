"""
transformer.py
Minimal Transformer encoder-decoder implementation from primitives.
- Embeddings + sinusoidal positional encoding
- Multi-head self-attention that returns attention weights
- Feed Forward Network
- EncoderLayer / DecoderLayer stacks
- Greedy decoding (returns attention maps for visualization)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (B, T, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # q,k,v: (B, T, d_model)
        B = q.size(0)

        # linear projections
        Q = self.w_q(q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        K = self.w_k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        # scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, Tq, Tk)
        if mask is not None:
            # mask shape broadcastable to (B, h, Tq, Tk)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(scores, dim=-1)  # (B, h, Tq, Tk)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)  # (B, h, Tq, d_k)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)  # (B, Tq, d_model)
        out = self.w_o(out)  # (B, Tq, d_model)
        return out, attn  # return attention weights for visualization


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        attn_out, _ = self.self_attn(x, x, x, mask=src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.enc_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        # x: (B, Tt, d_model)
        self_out, self_attn = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_out))
        enc_out, enc_attn = self.enc_attn(x, memory, memory, mask=memory_mask)
        x = self.norm2(x + self.dropout(enc_out))
        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout(ff_out))
        return x, self_attn, enc_attn


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128, n_heads=4,
                 num_encoder_layers=2, num_decoder_layers=2, d_ff=512, max_len=100, dropout=0.1):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_encoder_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_decoder_layers)])
        self.output_linear = nn.Linear(d_model, tgt_vocab_size)
        self.d_model = d_model

    def encode(self, src, src_mask=None):
        # src: (B, Ts)
        x = self.src_embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        attns = []
        for layer in self.enc_layers:
            x = layer(x, src_mask=src_mask)
            attns.append(None)
        return x, attns

    def decode(self, tgt, memory, tgt_mask=None, memory_mask=None):
        # tgt: (B, Tt)
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        self_attns = []
        enc_attns = []
        for layer in self.dec_layers:
            x, self_attn, enc_attn = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            self_attns.append(self_attn)
            enc_attns.append(enc_attn)
        return x, self_attns, enc_attns

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        # src: (B, Ts), tgt: (B, Tt)
        memory, _ = self.encode(src, src_mask=src_mask)
        dec_out, self_attns, enc_attns = self.decode(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        out = self.output_linear(dec_out)  # logits (B, Tt, Vt)
        return out, self_attns, enc_attns


def generate_square_subsequent_mask(sz):
    # causal mask for target (1 = allowed, 0 = masked)
    mask = torch.tril(torch.ones((sz, sz), dtype=torch.uint8))
    return mask  # (sz, sz)
