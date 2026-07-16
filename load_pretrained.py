"""
Load Pretrained FastFormer-BERT for Fine-tuning
================================================

This script demonstrates how to load the pretrained FastFormer-BERT model
and use it for downstream tasks.

Usage:
    from load_pretrained import load_fastformer_bert
    
    model, tokenizer = load_fastformer_bert("fastformer_bert_pretrained")
"""

import torch
import json
from pathlib import Path
from transformers import BertTokenizer

from model_updated import build_bert


def load_fastformer_bert(model_path, device=None):
    """
    Load pretrained FastFormer-BERT model
    
    Args:
        model_path: Path to the saved model directory
        device: Device to load model on (None = auto-detect)
    
    Returns:
        model: Loaded FastFormer-BERT model
        tokenizer: Associated tokenizer
    """
    
    model_path = Path(model_path)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading FastFormer-BERT from {model_path}")
    print(f"Device: {device}")
    
    # Load config
    with open(model_path / "config.json", "r") as f:
        config = json.load(f)
    
    print("\nModel Configuration:")
    print(f"  Hidden Size: {config['hidden_size']}")
    print(f"  Num Layers: {config['num_hidden_layers']}")
    print(f"  Num Heads: {config['num_attention_heads']}")
    print(f"  Attention Type: {config['attention_type']}")
    
    # Build model architecture
    model = build_bert(
        src_vocab_size=config['vocab_size'],
        src_seq_len=config['max_position_embeddings'],
        d_model=config['hidden_size'],
        N=config['num_hidden_layers'],
        h=config['num_attention_heads'],
        d_ff=config['intermediate_size'],
        type_vocab_size=config['type_vocab_size'],
        pad_token_id=config['pad_token_id'],
        dropout=config['hidden_dropout_prob'],
        attention_type=config['attention_type']
    )
    
    # Load weights
    print("\nLoading weights...")
    state_dict = torch.load(
        model_path / "pytorch_model.bin",
        map_location=device
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    
    print("\n✓ Model loaded successfully!")
    
    return model, tokenizer


def create_classifier_head(bert_model, num_labels, dropout=0.1):
    """
    Create a classification head for fine-tuning
    
    Args:
        bert_model: Pretrained FastFormer-BERT model
        num_labels: Number of output classes
        dropout: Dropout rate
    
    Returns:
        Complete model with classification head
    """
    
    import torch.nn as nn
    
    class FastFormerBERTClassifier(nn.Module):
        def __init__(self, bert, num_labels, dropout):
            super().__init__()
            self.bert = bert
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(bert.embeddings.word_embeddings.weight.shape[1], num_labels)
            
            # Initialize classifier
            nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.classifier.bias)
        
        def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
            sequence_output, pooled_output = self.bert(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            
            pooled_output = self.dropout(pooled_output)
            logits = self.classifier(pooled_output)
            
            loss = None
            if labels is not None:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits, labels)
                return loss, logits
            
            return logits
    
    return FastFormerBERTClassifier(bert_model, num_labels, dropout)


# Example usage
if __name__ == "__main__":
    print("="*80)
    print("EXAMPLE: Loading Pretrained FastFormer-BERT")
    print("="*80)
    print()
    
    # Load pretrained model
    model, tokenizer = load_fastformer_bert("fastformer_bert_pretrained")
    
    # Create classifier for sentiment analysis (2 classes)
    classifier = create_classifier_head(model, num_labels=2)
    
    print("\n" + "="*80)
    print("Model ready for fine-tuning!")
    print("="*80)
    print()
    print("Example fine-tuning code:")
    print("""
    # Prepare your dataset
    dataset = load_dataset("imdb")
    
    # Tokenize
    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
    
    dataset = dataset.map(tokenize, batched=True)
    
    # Create dataloader
    train_loader = DataLoader(dataset["train"], batch_size=16, shuffle=True)
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=2e-5)
    
    # Train
    classifier.train()
    for batch in train_loader:
        optimizer.zero_grad()
        loss, logits = classifier(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["label"]
        )
        loss.backward()
        optimizer.step()
    """)