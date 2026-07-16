import torch
import torch.nn as nn
import math
from gpu_profiler import GPUProfiler

profiler = GPUProfiler()


class fastformer_attentionblock(nn.Module):
    """
    FastFormer: Additive Attention Can Be All You Need
    Paper: https://arxiv.org/abs/2108.09084
    
    FIXED: 
    - Removed w_o projection to match model_updated.py structure
    - Changed -1e9 to -10000.0 for FP16 compatibility
    
    Key innovation: Replaces dot-product attention with element-wise additive attention,
    achieving linear complexity O(Nd) instead of quadratic O(N²d).
    """
    
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        
        assert d_model % h == 0, "d_model must be divisible by h"
        
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        
        # Standard Q, K, V projection matrices (NO w_o)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # FastFormer-specific: query and key transforms for additive attention
        self.w_alpha_q = nn.Linear(d_model, d_model)  # For query attention weights
        self.w_alpha_k = nn.Linear(d_model, d_model)  # For key attention weights
        
        self.dropout = nn.Dropout(dropout)
        
    def additive_attention(self, query, key, value, mask=None):
        """
        FastFormer's additive attention mechanism.
        
        Instead of: Attention(Q,K,V) = softmax(QK^T/√d)V  [O(N²d) complexity]
        Uses: Element-wise product with learned global context  [O(Nd) complexity]
        
        Args:
            query: (B, H, N, d_k)
            key: (B, H, N, d_k)
            value: (B, H, N, d_k)
            mask: (B, 1, 1, N) or None
            
        Returns:
            output: (B, H, N, d_k)
            attention_weights: (B, H, N) for visualization
        """
        B, H, N, d_k = query.shape
        
        # Merge heads for linear transforms: (B, H, N, d_k) -> (B, N, H*d_k)
        query_merged = query.transpose(1, 2).contiguous().view(B, N, H * d_k)
        key_merged = key.transpose(1, 2).contiguous().view(B, N, H * d_k)
        
        # Step 1: Compute query weights using additive scoring
        # α_query(i) = exp(W_α_q × query_i) / Σ exp(W_α_q × query_j)
        alpha_q = self.w_alpha_q(query_merged)  # (B, N, d_model)
        alpha_q = alpha_q.view(B, N, H, d_k).transpose(1, 2)  # (B, H, N, d_k)
        
        # Apply masking before softmax if provided
        if mask is not None:
            # mask shape: (B, 1, 1, N) -> we need to expand to (B, H, N, 1)
            mask_expanded = mask.transpose(-1, -2)  # (B, 1, N, 1)
            mask_expanded = mask_expanded.expand(B, H, N, 1)  # (B, H, N, 1)
            
            # FIXED: Use -10000.0 instead of -1e9 for FP16 compatibility
            # FP16 range: [-65504, 65504], so -10000 is safe
            alpha_q = alpha_q.masked_fill(mask_expanded == 0, -10000.0)
        
        # Compute attention weights: softmax over sequence dimension
        alpha_q = torch.softmax(alpha_q, dim=2)  # (B, H, N, d_k)
        
        if self.dropout is not None:
            alpha_q = self.dropout(alpha_q)
        
        # Step 2: Compute global query representation
        # global_query = Σ α_query(i) × query_i
        global_query = torch.sum(alpha_q * query, dim=2, keepdim=True)  # (B, H, 1, d_k)
        
        # Step 3: Compute key weights for modulating with global query
        # β_key(i) = exp(W_α_k × key_i) / Σ exp(W_α_k × key_j)
        alpha_k = self.w_alpha_k(key_merged)  # (B, N, d_model)
        alpha_k = alpha_k.view(B, N, H, d_k).transpose(1, 2)  # (B, H, N, d_k)
        
        # Apply masking before softmax if provided
        if mask is not None:
            # FIXED: Use -10000.0 instead of -1e9 for FP16 compatibility
            alpha_k = alpha_k.masked_fill(mask_expanded == 0, -10000.0)
        
        alpha_k = torch.softmax(alpha_k, dim=2)  # (B, H, N, d_k)
        
        if self.dropout is not None:
            alpha_k = self.dropout(alpha_k)
        
        # Step 4: Element-wise product of keys with global query
        # p_i = key_i ⊙ global_query
        key_context = key * global_query  # (B, H, N, d_k)
        
        # Step 5: Weighted combination with values
        # output_i = β_key(i) × key_context_i × value_i
        # This is the core FastFormer operation: additive attention
        output = alpha_k * key_context * value  # (B, H, N, d_k)
        
        # For visualization: aggregate attention weights
        attention_weights = torch.mean(alpha_k, dim=-1)  # (B, H, N)
        
        return output, attention_weights
    
    def forward(self, q, k, v, mask):
        """
        Forward pass
        NOTE: Returns output WITHOUT final projection (w_o removed)
        The projection is now handled by encoder_block.attention_output_dense
        """
        profiler.start()
        
        B, N, _ = q.shape
        
        # Linear projections (Q, K, V only)
        Q = self.w_q(q)  # (B, N, d_model)
        K = self.w_k(k)
        V = self.w_v(v)
        
        # Split heads: (B, N, d_model) -> (B, H, N, d_k)
        def split_heads(x):
            return x.view(B, N, self.h, self.d_k).transpose(1, 2)
        
        Q = split_heads(Q)
        K = split_heads(K)
        V = split_heads(V)
        
        # Apply FastFormer's additive attention
        x, self.attention_weights = self.additive_attention(Q, K, V, mask)
        
        # Merge heads: (B, H, N, d_k) -> (B, N, d_model)
        x = x.transpose(1, 2).contiguous().view(B, N, self.h * self.d_k)
        
        # REMOVED: x = self.w_o(x) - projection now happens in encoder_block
        
        profiler.end("FastFormerAttention")
        return x