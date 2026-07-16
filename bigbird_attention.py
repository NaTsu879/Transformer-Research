import torch
import torch.nn as nn
import math
from gpu_profiler import GPUProfiler

profiler = GPUProfiler()


class bigbird_attentionblock(nn.Module):
    """
    BigBird Block-Sparse Attention
    FIXED: Removed w_o projection to match model_updated.py structure
    The output projection is now handled by encoder_block.attention_output_dense
    """

    def __init__(self, d_model: int, h: int, dropout: float, block_size: int = 16, 
                 window_size: int = 3, num_global_tokens: int = 1,
                 num_random_tokens: int = 3):
        super().__init__()

        assert d_model % h == 0, "d_model must be divisible by h"
        assert window_size % 2 == 1, "window_size must be odd"

        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h

        # Q, K, V projections only (NO w_o)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        # REMOVED: self.w_o - output projection now in encoder_block
        
        self.dropout = nn.Dropout(dropout)

        # BigBird hyper-params
        self.block_size = block_size          # b
        self.window_size = window_size        # w  (number of blocks)
        self.num_global_blocks = num_global_tokens  # g
        self.num_random_blocks = num_random_tokens  # r

    @staticmethod
    def _blockify(x: torch.Tensor, block_size: int) -> torch.Tensor:
        """Blockify (batch, heads, seq_len, d_k) → (batch, heads, num_blocks, block_size, d_k)"""
        B, H, N, D = x.shape
        nb = N // block_size
        return x.view(B, H, nb, block_size, D)

    @staticmethod
    def _rolled_key_blocks(K_blk: torch.Tensor, window_size: int) -> torch.Tensor:
        """
        Build rolled key tensor for window attention
        Input  K_blk : (B, H, nb, b, d_k)
        Output rolled: (B, H, nb, w*b, d_k)
        """
        half = window_size // 2          
        rolls = []
        for shift in range(-half, half + 1):   # -1, 0, +1 for w=3
            rolled = torch.roll(K_blk, shifts=-shift, dims=2)
            rolls.append(rolled)
        # stack → (B, H, nb, w, b, d_k) then merge w*b
        stacked = torch.stack(rolls, dim=3)          # (B,H,nb,w,b,d_k)
        B, H, nb, w, b, d_k = stacked.shape
        return stacked.view(B, H, nb, w * b, d_k)    # (B,H,nb,w*b,d_k)

    @staticmethod
    def _random_key_blocks(K_blk, num_random_blocks):
        """
        Gather r random key blocks per query block
        Returns (B, H, nb, r*b, d_k)
        """
        B, H, nb, b, d_k = K_blk.shape
        r = num_random_blocks
        
        rand_idx = torch.stack(
            [torch.randperm(nb, device=K_blk.device)[:r] for _ in range(nb)], dim=0
        )  # (nb, r)
        
        chunks = []
        for qi in range(nb):
            idx = rand_idx[qi]               # (r,)
            gathered = K_blk[:, :, idx, :, :]  # (B, H, r, b, d_k)
            chunks.append(gathered.reshape(B, H, 1, r * b, d_k))
        
        return torch.cat(chunks, dim=2)      # (B, H, nb, r*b, d_k)

    def _block_sparse_attention(
        self,
        Q: torch.Tensor,   # (B, H, N, d_k)
        K: torch.Tensor,   # (B, H, N, d_k)
        V: torch.Tensor,   # (B, H, N, d_k)
        padding_mask,      # original padding mask or None
    ) -> torch.Tensor:
        """Core block-sparse attention computation"""

        B, H, N, d_k = Q.shape
        b = self.block_size
        nb = N // b
        g = self.num_global_blocks
        w = self.window_size
        r = self.num_random_blocks

        assert N % b == 0, (
            f"seq_len ({N}) must be divisible by block_size ({b})"
        )
        assert g < nb, "num_global_blocks must be < total number of blocks"

        # ── 1. Blockify Q, K, V ──────────────────────────────────────
        Q_blk = self._blockify(Q, b)   # (B, H, nb, b, d_k)
        K_blk = self._blockify(K, b)   # (B, H, nb, b, d_k)
        V_blk = self._blockify(V, b)   # (B, H, nb, b, d_k)

        # ── 2. Global key blocks ────────────────────────────────────
        # Shape: (B, H, nb, g*b, d_k)
        K_global = K_blk[:, :, :g, :, :].reshape(B, H, 1, g * b, d_k).expand(B, H, nb, -1, -1)
        V_global = V_blk[:, :, :g, :, :].reshape(B, H, 1, g * b, d_k).expand(B, H, nb, -1, -1)

        # ── 3. Window (local) key blocks via rolling ────────────────
        # Shape: (B, H, nb, w*b, d_k)
        K_window = self._rolled_key_blocks(K_blk, w)
        V_window = self._rolled_key_blocks(V_blk, w)

        # ── 4. Random key blocks via gather ─────────────────────────
        # Shape: (B, H, nb, r*b, d_k)
        K_random = self._random_key_blocks(K_blk, r)
        V_random = self._random_key_blocks(V_blk, r)

        # ── 5. Concatenate → K'': (B, H, nb, (g+w+r)*b, d_k) ────────
        K_prime = torch.cat([K_global, K_window, K_random], dim=3)
        V_prime = torch.cat([V_global, V_window, V_random], dim=3)

        # ── 6. Compute attention scores ─────────────────────────────
        # Q_blk  : (B, H, nb, b,         d_k)
        # K_prime: (B, H, nb, (g+w+r)*b, d_k)  → transpose last two dims
        scale = math.sqrt(d_k)
        # attn_scores: (B, H, nb, b, (g+w+r)*b)
        attn_scores = torch.einsum("bhnid,bhnjd->bhnij", Q_blk, K_prime) / scale

        # Apply softmax
        attn_scores = attn_scores.softmax(dim=-1)

        if self.dropout is not None:
            attn_scores = self.dropout(attn_scores)

        # ── 7. Compute output ───────────────────────────────────────
        # out: (B, H, nb, b, d_k)
        out_blk = torch.einsum("bhnij,bhnjd->bhnid", attn_scores, V_prime)

        # ── 8. Reshape back ─────────────────────────────────────────
        # (B, H, nb, b, d_k) → (B, H, N, d_k)
        out = out_blk.reshape(B, H, N, d_k)

        return out

    def forward(self, q, k, v, mask):
        """
        Forward pass
        NOTE: Returns output WITHOUT final projection (w_o removed)
        The projection is now handled by encoder_block.attention_output_dense
        """
        profiler.start()

        B, N, _ = q.shape

        # Linear projections (Q, K, V only)
        Q = self.w_q(q)   # (B, N, d_model)
        K = self.w_k(k)
        V = self.w_v(v)

        # Split heads: (B, H, N, d_k)
        def split_heads(x):
            return x.view(B, N, self.h, self.d_k).transpose(1, 2)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # Block-sparse attention
        x = self._block_sparse_attention(Q, K, V, mask)

        # Merge heads: (B, N, d_model)
        x = x.transpose(1, 2).contiguous().view(B, N, self.h * self.d_k)
        # REMOVED: x = self.w_o(x) - projection now happens in encoder_block

        profiler.end("BigBirdBlockAttention")
        return x