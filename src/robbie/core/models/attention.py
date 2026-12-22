"""Causal Multi-Head Self-Attention implementation for Project Robbie (Phase 3)."""

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention mechanism.

    Allows tokens in a sequence to attend to all preceding tokens,
    capturing long-range contextual and grammatical dependencies.
    """

    def __init__(
        self,
        n_embd: int = 128,
        n_head: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        # Key, Query, Value projections combined into a single linear layer
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)

        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

        # Regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: lower-triangular matrix ensuring tokens only attend to past positions
        # Shape: (1, 1, block_size, block_size)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(
                1, 1, block_size, block_size
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass for causal multi-head attention with optional KV caching.

        Args:
            x: Input tensor of shape (Batch, Seq_Len, Embedding_Dim)
            past_kv: Optional tuple of cached (key, value) tensors of shape
                (Batch, n_head, Past_Len, head_dim)
            use_cache: When True, returns (output, (key, value)) for incremental decoding

        Returns:
            Output tensor of shape (Batch, Seq_Len, Embedding_Dim), or
            (output, present_kv) when use_cache=True.
        """
        B, T, C = x.shape  # Batch size, Sequence length, Embedding dimension (n_embd)

        # 1. Project Q, K, V in a single pass: (B, T, 3 * C)
        qkv = self.c_attn(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # 2. Reshape into heads: (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 3. Append cached keys/values along the sequence dimension
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        present_kv = (k, v) if use_cache else None
        total_k_len = k.size(-2)
        dropout_p = self.attn_dropout.p if self.training else 0.0

        # PyTorch selects memory-efficient CUDA attention when available. Keep
        # the legacy mask buffer above so existing checkpoints remain loadable.
        if past_kv is None or total_k_len == T:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p,
            )
        elif T == 1:
            # Single-token decode attends to all cached keys plus itself.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=False, dropout_p=dropout_p,
            )
        else:
            # Multi-token continuation with cached prefix: query at past_len + i
            # may attend to keys at index <= past_len + i (True = attend).
            past_len = total_k_len - T
            q_pos = torch.arange(past_len, total_k_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k_len, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, dropout_p=dropout_p,
            )

        # 4. Concatenate all heads back together: (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 5. Output projection with residual dropout
        out = self.resid_dropout(self.c_proj(y))
        if use_cache:
            return out, present_kv
        return out
