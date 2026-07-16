import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

# ============================================================================
# ATTENTION MECHANISM INTERFACE
# ============================================================================

class AttentionMechanism(nn.Module):
    """
    Base class for all attention mechanisms.
    All custom attention implementations should inherit from this.
    """
    def __init__(self, hidden_size: int, num_attention_heads: int, dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.dropout_rate = dropout
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
            attention_mask: (batch, 1, 1, seq_len) - additive mask with -10000 for masked positions
            
        Returns:
            context_layer: (batch, seq_len, hidden_size)
        """
        raise NotImplementedError("Subclasses must implement forward method")


# ============================================================================
# STANDARD BERT SELF-ATTENTION
# ============================================================================

class StandardBERTSelfAttention(AttentionMechanism):
    """
    Standard multi-head self-attention mechanism for BERT
    """
    def __init__(self, hidden_size: int, num_attention_heads: int, dropout: float):
        super().__init__(hidden_size, num_attention_heads, dropout)
        
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_attention_heads {num_attention_heads}"
            )
            
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transpose from (batch, seq_len, hidden) to (batch, heads, seq_len, head_size)
        """
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Linear projections
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Compute attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # Apply attention mask (additive mask)
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
            
        # Normalize attention scores to probabilities
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        
        # Apply dropout
        attention_probs = self.dropout(attention_probs)
        
        # Compute context layer
        context_layer = torch.matmul(attention_probs, value_layer)
        
        # Transpose back to (batch, seq_len, heads, head_size)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        
        # Reshape to (batch, seq_len, hidden_size)
        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_shape)
        
        return context_layer


# ============================================================================
# BIGBIRD SPARSE ATTENTION
# ============================================================================

class BigBirdBERTSelfAttention(AttentionMechanism):
    """
    BigBird sparse attention mechanism for BERT
    Uses block-sparse attention pattern: global + sliding window + random blocks
    """
    def __init__(self, hidden_size: int, num_attention_heads: int, dropout: float,
                 block_size: int = 16, window_size: int = 3, 
                 num_global_tokens: int = 1, num_random_tokens: int = 3):
        super().__init__(hidden_size, num_attention_heads, dropout)
        
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_attention_heads {num_attention_heads}"
            )
        
        assert window_size % 2 == 1, "window_size must be odd"
        
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # BigBird hyper-parameters
        self.block_size = block_size
        self.window_size = window_size
        self.num_global_blocks = num_global_tokens
        self.num_random_blocks = num_random_tokens
    
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Transpose from (batch, seq_len, hidden) to (batch, heads, seq_len, head_size)"""
        B, N, _ = x.shape
        new_shape = (B, N, self.num_attention_heads, self.attention_head_size)
        x = x.view(new_shape)
        return x.permute(0, 2, 1, 3)
    
    @staticmethod
    def _blockify(x: torch.Tensor, block_size: int) -> torch.Tensor:
        """Convert (B, H, N, D) → (B, H, num_blocks, block_size, D)"""
        B, H, N, D = x.shape
        nb = N // block_size
        return x.view(B, H, nb, block_size, D)
    
    @staticmethod
    def _rolled_key_blocks(K_blk: torch.Tensor, window_size: int) -> torch.Tensor:
        """Build rolled key tensor for window attention"""
        half = window_size // 2
        rolls = []
        for shift in range(-half, half + 1):
            rolled = torch.roll(K_blk, shifts=-shift, dims=2)
            rolls.append(rolled)
        stacked = torch.stack(rolls, dim=3)
        B, H, nb, w, b, d_k = stacked.shape
        return stacked.view(B, H, nb, w * b, d_k)
    
    @staticmethod
    def _random_key_blocks(K_blk, num_random_blocks):
        """Gather random key blocks per query block"""
        B, H, nb, b, d_k = K_blk.shape
        r = num_random_blocks
        
        rand_idx = torch.stack(
            [torch.randperm(nb, device=K_blk.device)[:r] for _ in range(nb)], dim=0
        )
        
        chunks = []
        for qi in range(nb):
            idx = rand_idx[qi]
            gathered = K_blk[:, :, idx, :, :]
            chunks.append(gathered.reshape(B, H, 1, r * b, d_k))
        
        return torch.cat(chunks, dim=2)
    
    def _block_sparse_attention(self, Q: torch.Tensor, K: torch.Tensor, 
                               V: torch.Tensor, padding_mask) -> torch.Tensor:
        """Core block-sparse attention computation"""
        B, H, N, d_k = Q.shape
        b = self.block_size
        nb = N // b
        g = self.num_global_blocks
        w = self.window_size
        r = self.num_random_blocks
        
        assert N % b == 0, f"seq_len ({N}) must be divisible by block_size ({b})"
        assert g < nb, "num_global_blocks must be < total number of blocks"
        
        # Blockify Q, K, V
        Q_blk = self._blockify(Q, b)
        K_blk = self._blockify(K, b)
        V_blk = self._blockify(V, b)
        
        # Global key blocks
        K_global = K_blk[:, :, :g, :, :].reshape(B, H, 1, g * b, d_k).expand(B, H, nb, -1, -1)
        V_global = V_blk[:, :, :g, :, :].reshape(B, H, 1, g * b, d_k).expand(B, H, nb, -1, -1)
        
        # Window (local) key blocks
        K_window = self._rolled_key_blocks(K_blk, w)
        V_window = self._rolled_key_blocks(V_blk, w)
        
        # Random key blocks
        K_random = self._random_key_blocks(K_blk, r)
        V_random = self._random_key_blocks(V_blk, r)
        
        # Concatenate all keys/values
        K_prime = torch.cat([K_global, K_window, K_random], dim=3)
        V_prime = torch.cat([V_global, V_window, V_random], dim=3)
        
        # Compute attention scores
        scale = math.sqrt(d_k)
        attn_scores = torch.einsum("bhnid,bhnjd->bhnij", Q_blk, K_prime) / scale
        
        # Apply softmax and dropout
        attn_scores = attn_scores.softmax(dim=-1)
        if self.dropout is not None:
            attn_scores = self.dropout(attn_scores)
        
        # Compute output
        out_blk = torch.einsum("bhnij,bhnjd->bhnid", attn_scores, V_prime)
        
        # Reshape back
        out = out_blk.reshape(B, H, N, d_k)
        return out
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = hidden_states.shape
        
        # Linear projections
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Block-sparse attention
        context_layer = self._block_sparse_attention(query_layer, key_layer, value_layer, attention_mask)
        
        # Transpose back and reshape
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_shape)
        
        return context_layer


# ============================================================================
# ATTENTION MECHANISM FACTORY
# ============================================================================

def create_attention_mechanism(attention_type: str, hidden_size: int, 
                              num_attention_heads: int, dropout: float,
                              **kwargs) -> AttentionMechanism:
    """
    Factory function to create different attention mechanisms.
    
    Args:
        attention_type: Type of attention mechanism
            - 'standard': Standard multi-head attention
            - 'bigbird': BigBird sparse attention
            - [Add more types here in future]
        hidden_size: Hidden dimension
        num_attention_heads: Number of attention heads
        dropout: Dropout rate
        **kwargs: Additional parameters specific to each attention type
        
    Returns:
        AttentionMechanism instance
        
    Examples:
        # Standard attention
        attn = create_attention_mechanism('standard', 768, 12, 0.1)
        
        # BigBird attention
        attn = create_attention_mechanism('bigbird', 768, 12, 0.1,
                                         block_size=16, window_size=3,
                                         num_global_tokens=1, num_random_tokens=3)
    """
    
    if attention_type == 'standard':
        return StandardBERTSelfAttention(hidden_size, num_attention_heads, dropout)
    
    elif attention_type == 'bigbird':
        block_size = kwargs.get('block_size', 16)
        window_size = kwargs.get('window_size', 3)
        num_global_tokens = kwargs.get('num_global_tokens', 1)
        num_random_tokens = kwargs.get('num_random_tokens', 3)
        
        return BigBirdBERTSelfAttention(
            hidden_size, num_attention_heads, dropout,
            block_size=block_size,
            window_size=window_size,
            num_global_tokens=num_global_tokens,
            num_random_tokens=num_random_tokens
        )
    
    # ========================================================================
    # ADD NEW ATTENTION MECHANISMS HERE
    # ========================================================================
    # elif attention_type == 'linformer':
    #     from linformer_attention import LinformerBERTSelfAttention
    #     projection_dim = kwargs.get('projection_dim', 256)
    #     return LinformerBERTSelfAttention(hidden_size, num_attention_heads, 
    #                                       dropout, projection_dim=projection_dim)
    #
    # elif attention_type == 'performer':
    #     from performer_attention import PerformerBERTSelfAttention
    #     num_features = kwargs.get('num_features', 256)
    #     return PerformerBERTSelfAttention(hidden_size, num_attention_heads,
    #                                       dropout, num_features=num_features)
    #
    # elif attention_type == 'longformer':
    #     from longformer_attention import LongformerBERTSelfAttention
    #     attention_window = kwargs.get('attention_window', 512)
    #     return LongformerBERTSelfAttention(hidden_size, num_attention_heads,
    #                                        dropout, attention_window=attention_window)
    # ========================================================================
    
    else:
        raise ValueError(f"Unknown attention type: {attention_type}. "
                        f"Available types: 'standard', 'bigbird'")


# ============================================================================
# BERT EMBEDDINGS
# ============================================================================

class BERTEmbeddings(nn.Module):
    """BERT Embeddings: Token + Position + Segment Embeddings"""
    def __init__(self, vocab_size: int, hidden_size: int, max_position_embeddings: int,
                 type_vocab_size: int, dropout: float, pad_token_id: int = 0):
        super().__init__()
        
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        
        self.register_buffer(
            "position_ids",
            torch.arange(max_position_embeddings).expand((1, -1)),
            persistent=False
        )
        
        self.register_buffer(
            "token_type_ids",
            torch.zeros(self.position_ids.size(), dtype=torch.long),
            persistent=False
        )
        
    def forward(self, input_ids: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq_length = input_ids.size(1)
        
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
            
        if token_type_ids is None:
            token_type_ids = self.token_type_ids[:, :seq_length].expand(input_ids.shape[0], -1)
            
        word_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


# ============================================================================
# BERT ATTENTION COMPONENTS
# ============================================================================

class BERTSelfOutput(nn.Module):
    """Output projection and residual connection after self-attention"""
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BERTAttention(nn.Module):
    """Complete BERT attention layer with configurable attention mechanism"""
    def __init__(self, hidden_size: int, num_attention_heads: int, dropout: float,
                 attention_type: str = 'standard', attention_config: dict = None):
        super().__init__()
        
        # Create attention mechanism using factory
        if attention_config is None:
            attention_config = {}
        
        self.self = create_attention_mechanism(
            attention_type, hidden_size, num_attention_heads, dropout, **attention_config
        )
        self.output = BERTSelfOutput(hidden_size, dropout)
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self_output = self.self(hidden_states, attention_mask)
        attention_output = self.output(self_output, hidden_states)
        return attention_output


# ============================================================================
# BERT FEED-FORWARD
# ============================================================================

class BERTIntermediate(nn.Module):
    """Feed-forward intermediate layer"""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = nn.functional.gelu(hidden_states)
        return hidden_states


class BERTOutput(nn.Module):
    """Feed-forward output layer"""
    def __init__(self, intermediate_size: int, hidden_size: int, dropout: float):
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


# ============================================================================
# BERT LAYER
# ============================================================================

class BERTLayer(nn.Module):
    """One complete BERT transformer layer with configurable attention"""
    def __init__(self, hidden_size: int, num_attention_heads: int, 
                 intermediate_size: int, dropout: float,
                 attention_type: str = 'standard', attention_config: dict = None):
        super().__init__()
        self.attention = BERTAttention(hidden_size, num_attention_heads, dropout,
                                      attention_type, attention_config)
        self.intermediate = BERTIntermediate(hidden_size, intermediate_size)
        self.output = BERTOutput(intermediate_size, hidden_size, dropout)
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output


# ============================================================================
# BERT ENCODER
# ============================================================================

class BERTEncoder(nn.Module):
    """Stack of BERT transformer layers with configurable attention"""
    def __init__(self, num_hidden_layers: int, hidden_size: int, 
                 num_attention_heads: int, intermediate_size: int, dropout: float,
                 attention_type: str = 'standard', attention_config: dict = None):
        super().__init__()
        self.layer = nn.ModuleList([
            BERTLayer(hidden_size, num_attention_heads, intermediate_size, dropout,
                     attention_type, attention_config)
            for _ in range(num_hidden_layers)
        ])
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        return hidden_states


# ============================================================================
# BERT POOLER
# ============================================================================

class BERTPooler(nn.Module):
    """Pooler to get sentence representation from [CLS] token"""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


# ============================================================================
# BERT MODEL
# ============================================================================

class BERTModel(nn.Module):
    """BERT Base Model with configurable attention mechanism"""
    def __init__(self, vocab_size: int = 30522, hidden_size: int = 768,
                 num_hidden_layers: int = 12, num_attention_heads: int = 12,
                 intermediate_size: int = 3072, max_position_embeddings: int = 512,
                 type_vocab_size: int = 2, dropout: float = 0.1, pad_token_id: int = 0,
                 attention_type: str = 'standard', attention_config: dict = None):
        super().__init__()
        
        self.embeddings = BERTEmbeddings(
            vocab_size, hidden_size, max_position_embeddings,
            type_vocab_size, dropout, pad_token_id
        )
        
        self.encoder = BERTEncoder(
            num_hidden_layers, hidden_size, num_attention_heads,
            intermediate_size, dropout, attention_type, attention_config
        )
        
        self.pooler = BERTPooler(hidden_size)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights following BERT paper"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
            
    def get_extended_attention_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Convert attention_mask to additive mask format"""
        if attention_mask.dim() == 2:
            extended_attention_mask = attention_mask[:, None, None, :]
        elif attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        else:
            raise ValueError(f"Wrong shape for attention_mask (shape {attention_mask.shape})")
            
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        return extended_attention_mask
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None, position_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
            
        extended_attention_mask = self.get_extended_attention_mask(attention_mask)
        
        embedding_output = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids
        )
        
        sequence_output = self.encoder(embedding_output, extended_attention_mask)
        pooled_output = self.pooler(sequence_output)
        
        return sequence_output, pooled_output


# ============================================================================
# BERT FOR TASKS
# ============================================================================

class BERTLMPredictionHead(nn.Module):
    """Prediction head for Masked Language Modeling"""
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.transform = nn.Linear(hidden_size, hidden_size)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.decoder.bias = self.bias
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.transform(hidden_states)
        hidden_states = nn.functional.gelu(hidden_states)
        hidden_states = self.decoder(hidden_states)
        return hidden_states


class BERTForSequenceClassification(nn.Module):
    """BERT for sequence classification with configurable attention"""
    def __init__(self, num_labels: int, vocab_size: int = 30522, hidden_size: int = 768,
                 num_hidden_layers: int = 12, num_attention_heads: int = 12,
                 intermediate_size: int = 3072, max_position_embeddings: int = 512,
                 type_vocab_size: int = 2, dropout: float = 0.1, pad_token_id: int = 0,
                 attention_type: str = 'standard', attention_config: dict = None):
        super().__init__()
        
        self.num_labels = num_labels
        
        self.bert = BERTModel(
            vocab_size, hidden_size, num_hidden_layers, num_attention_heads,
            intermediate_size, max_position_embeddings, type_vocab_size,
            dropout, pad_token_id, attention_type, attention_config
        )
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None) -> Tuple:
        _, pooled_output = self.bert(input_ids, attention_mask, token_type_ids)
        
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss_fct = nn.MSELoss()
                loss = loss_fct(logits.squeeze(), labels.squeeze())
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits, labels)
            return loss, logits
            
        return logits


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_bert_base_uncased(task: str = "base", attention_type: str = 'standard',
                             attention_config: dict = None, **kwargs):
    """
    Factory function to create BERT-base-uncased model with configurable attention
    
    Args:
        task: Type of task ('base', 'classification', etc.)
        attention_type: Type of attention mechanism
            - 'standard': Standard multi-head attention (default)
            - 'bigbird': BigBird sparse attention
        attention_config: Configuration for attention mechanism
            For 'bigbird': {
                'block_size': 16,
                'window_size': 3,
                'num_global_tokens': 1,
                'num_random_tokens': 3
            }
        **kwargs: Task-specific arguments
        
    Examples:
        # Standard BERT
        model = create_bert_base_uncased('base')
        
        # BERT with BigBird attention
        model = create_bert_base_uncased('base', attention_type='bigbird',
                                        attention_config={'block_size': 16})
        
        # Classification with BigBird
        model = create_bert_base_uncased('classification', num_labels=2,
                                        attention_type='bigbird')
    """
    
    config = {
        'vocab_size': 30522,
        'hidden_size': 768,
        'num_hidden_layers': 12,
        'num_attention_heads': 12,
        'intermediate_size': 3072,
        'max_position_embeddings': 512,
        'type_vocab_size': 2,
        'dropout': 0.1,
        'pad_token_id': 0,
        'attention_type': attention_type,
        'attention_config': attention_config
    }
    
    if task == 'base':
        return BERTModel(**config)
    
    elif task == 'classification':
        num_labels = kwargs.get('num_labels', 2)
        return BERTForSequenceClassification(num_labels=num_labels, **config)
    
    else:
        raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    print("Creating standard BERT...")
    model = create_bert_base_uncased('base')
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\nCreating BERT with BigBird attention...")
    model_bigbird = create_bert_base_uncased('base', attention_type='bigbird')
    print(f"Parameters: {sum(p.numel() for p in model_bigbird.parameters()):,}")
    
    print("\nBERT with flexible attention system ready!")