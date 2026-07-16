"""
FastFormer-BERT Fine-tuning on IMDB Sentiment Analysis
=======================================================

This script fine-tunes the pretrained FastFormer-BERT model on IMDB dataset
for binary sentiment classification (positive/negative reviews).

Expected results:
- Training time: ~2-3 hours (4 epochs)
- Expected accuracy: 88-92% (comparable to standard BERT)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from datasets import load_dataset
from transformers import BertTokenizer
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    roc_auc_score, 
    confusion_matrix
)
from tqdm import tqdm
from pathlib import Path
import json

from model_updated import build_bert


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    # Model paths
    pretrained_model_dir = "fastformer_bert_pretrained"
    save_dir = "fastformer_classifier_imdb"
    
    # Model architecture (must match pretrained model)
    vocab_size = 30522
    max_length = 512
    d_model = 768
    n_layers = 12
    n_heads = 12
    d_ff = 3072
    type_vocab_size = 2
    pad_token_id = 0
    dropout = 0.1
    
    # Fine-tuning hyperparameters
    batch_size = 8
    epochs = 4
    learning_rate = 2e-5
    warmup_ratio = 0.1
    gradient_clip = 1.0
    weight_decay = 0.01
    
    # System
    mixed_precision = True
    num_workers = 4
    seed = 42
    
    # Logging
    log_every = 100
    eval_every_epoch = True


config = Config()


# ============================================================================
# SETUP
# ============================================================================

def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def get_device():
    """Get the best available device"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_pretrained_fastformer_bert(model_dir, device):
    """
    Load pretrained FastFormer-BERT model
    
    Args:
        model_dir: Directory containing pretrained model
        device: Device to load model on
        
    Returns:
        model: Loaded FastFormer-BERT model
        tokenizer: Associated tokenizer
    """
    
    print("\n" + "="*80)
    print("LOADING PRETRAINED FASTFORMER-BERT")
    print("="*80 + "\n")
    
    model_path = Path(model_dir)
    
    # Load config
    with open(model_path / "config.json", "r") as f:
        model_config = json.load(f)
    
    print("Model Configuration:")
    print(f"  Hidden Size: {model_config['hidden_size']}")
    print(f"  Num Layers: {model_config['num_hidden_layers']}")
    print(f"  Num Heads: {model_config['num_attention_heads']}")
    print(f"  Attention Type: {model_config['attention_type']}")
    print()
    
    # Build model architecture
    print("Building FastFormer-BERT architecture...")
    model = build_bert(
        src_vocab_size=model_config['vocab_size'],
        src_seq_len=model_config['max_position_embeddings'],
        d_model=model_config['hidden_size'],
        N=model_config['num_hidden_layers'],
        h=model_config['num_attention_heads'],
        d_ff=model_config['intermediate_size'],
        type_vocab_size=model_config['type_vocab_size'],
        pad_token_id=model_config['pad_token_id'],
        dropout=model_config['hidden_dropout_prob'],
        attention_type=model_config['attention_type']
    )
    
    # Load pretrained weights
    print("Loading pretrained weights...")
    state_dict = torch.load(
        model_path / "pytorch_model.bin",
        map_location=device
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    
    print("✓ Pretrained model loaded successfully!")
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    print("✓ Tokenizer loaded!")
    
    # Print model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print()
    
    return model, tokenizer


# ============================================================================
# CLASSIFIER MODEL
# ============================================================================

class FastFormerBERTClassifier(nn.Module):
    """
    FastFormer-BERT with classification head for sentiment analysis
    """
    
    def __init__(self, bert_model, num_labels=2, dropout=0.1):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            bert_model.embeddings.word_embeddings.weight.shape[1], 
            num_labels
        )
        
        # Initialize classifier head with BERT-style initialization
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        # Get BERT outputs
        sequence_output, pooled_output = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Apply dropout and classify
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            return loss, logits
        
        return logits


# ============================================================================
# DATASET LOADING
# ============================================================================

def load_imdb_dataset(tokenizer, max_length):
    """Load and tokenize IMDB dataset"""
    
    print("\n" + "="*80)
    print("LOADING IMDB DATASET")
    print("="*80 + "\n")
    
    print("Loading IMDB dataset from HuggingFace...")
    dataset = load_dataset("imdb")
    
    print(f"Dataset loaded successfully!")
    print(f"  Train samples: {len(dataset['train']):,}")
    print(f"  Test samples: {len(dataset['test']):,}")
    print()
    
    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
    
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        desc="Tokenizing"
    )
    
    # Set format for PyTorch
    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )
    
    print("✓ Dataset prepared!")
    print()
    
    return tokenized_dataset


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, scaler, device, epoch, config):
    """Train for one epoch"""
    
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{config.epochs} [Train]",
        ncols=120
    )
    
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if config.mixed_precision:
            with autocast():
                loss, logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
        else:
            loss, logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
        
        # Backward pass
        if config.mixed_precision:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        running_acc = accuracy_score(all_labels, all_preds)
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss/(batch_idx+1):.4f}',
            'acc': f'{running_acc:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })
        
        # Logging
        if (batch_idx + 1) % config.log_every == 0:
            print(f"\n  Step {batch_idx+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Acc: {running_acc:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
    
    # Calculate epoch metrics
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, device, epoch, config):
    """Evaluate the model"""
    
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{config.epochs} [Eval]",
        ncols=120
    )
    
    with torch.no_grad():
        for batch in pbar:
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            # Forward pass
            if config.mixed_precision:
                with autocast():
                    loss, logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
            else:
                loss, logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
            
            # Track metrics
            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
            # Update progress bar
            running_acc = accuracy_score(all_labels, all_preds)
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{running_acc:.4f}'
            })
    
    # Calculate metrics
    eval_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    return {
        'loss': eval_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


# ============================================================================
# SAVE MODEL
# ============================================================================

def save_model(model, tokenizer, save_dir, metrics):
    """Save fine-tuned model"""
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("SAVING FINE-TUNED MODEL")
    print("="*80 + "\n")
    
    # Save model weights
    torch.save(model.state_dict(), save_path / "classifier_model.pt")
    print(f"✓ Model saved to {save_path / 'classifier_model.pt'}")
    
    # Save tokenizer
    tokenizer.save_pretrained(save_path)
    print(f"✓ Tokenizer saved to {save_path}")
    
    # Save config
    model_config = {
        "model_type": "fastformer-bert-classifier",
        "attention_type": "fastformer",
        "num_labels": 2,
        "task": "sentiment-analysis",
        "dataset": "imdb"
    }
    
    with open(save_path / "config.json", "w") as f:
        json.dump(model_config, f, indent=2)
    print(f"✓ Config saved to {save_path / 'config.json'}")
    
    # Save metrics
    with open(save_path / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved to {save_path / 'test_metrics.json'}")
    
    print("\n" + "="*80)
    print(f"Model saved to: {save_path.absolute()}")
    print("="*80 + "\n")


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    # Setup
    set_seed(config.seed)
    device = get_device()
    
    print("\n" + "="*80)
    print("FASTFORMER-BERT FINE-TUNING ON IMDB")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Task: Sentiment Analysis (Binary Classification)")
    print(f"  Dataset: IMDB Movie Reviews")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Max Length: {config.max_length}")
    print(f"  Mixed Precision: {config.mixed_precision}")
    print()
    
    # Load pretrained model
    bert_model, tokenizer = load_pretrained_fastformer_bert(
        config.pretrained_model_dir,
        device
    )
    
    # Create classifier
    print("Creating classification model...")
    model = FastFormerBERTClassifier(
        bert_model,
        num_labels=2,
        dropout=config.dropout
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Classifier created")
    print(f"  Total parameters: {total_params:,}")
    print()
    
    # Load dataset
    dataset = load_imdb_dataset(tokenizer, config.max_length)
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader = DataLoader(
        dataset["train"],
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True if device.type == "cuda" else False
    )
    
    test_loader = DataLoader(
        dataset["test"],
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True if device.type == "cuda" else False
    )
    print(f"✓ Dataloaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print()
    
    # Setup optimizer and scheduler
    print("Setting up optimizer and scheduler...")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        eps=1e-8,
        weight_decay=config.weight_decay
    )
    
    total_steps = len(train_loader) * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    scaler = GradScaler() if config.mixed_precision else None
    
    print(f"✓ Optimizer: AdamW (lr={config.learning_rate})")
    print(f"✓ Scheduler: Linear warmup + decay")
    print(f"  Total steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")
    if config.mixed_precision:
        print(f"✓ Mixed precision training enabled")
    print()
    
    # Training loop
    print("="*80)
    print("STARTING FINE-TUNING")
    print("="*80 + "\n")
    
    best_accuracy = 0.0
    best_metrics = None
    
    for epoch in range(config.epochs):
        print(f"\n{'='*80}")
        print(f"EPOCH {epoch+1}/{config.epochs}")
        print(f"{'='*80}\n")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            device, epoch, config
        )
        
        print(f"\nEpoch {epoch+1} Training Summary:")
        print(f"  Loss: {train_loss:.4f}")
        print(f"  Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
        
        # Evaluate
        if config.eval_every_epoch:
            eval_metrics = evaluate(
                model, test_loader, device, epoch, config
            )
            
            print(f"\nEpoch {epoch+1} Evaluation Summary:")
            print(f"  Loss: {eval_metrics['loss']:.4f}")
            print(f"  Accuracy: {eval_metrics['accuracy']:.4f} ({eval_metrics['accuracy']*100:.2f}%)")
            print(f"  Precision: {eval_metrics['precision']:.4f}")
            print(f"  Recall: {eval_metrics['recall']:.4f}")
            print(f"  F1 Score: {eval_metrics['f1']:.4f}")
            print(f"  ROC-AUC: {eval_metrics['roc_auc']:.4f}")
            
            # Save best model
            if eval_metrics['accuracy'] > best_accuracy:
                best_accuracy = eval_metrics['accuracy']
                best_metrics = eval_metrics
                print(f"\n  ✓ New best accuracy! Saving model...")
                save_model(model, tokenizer, config.save_dir, best_metrics)
    
    # Final evaluation
    print("\n" + "="*80)
    print("FINAL EVALUATION")
    print("="*80 + "\n")
    
    final_metrics = evaluate(model, test_loader, device, config.epochs-1, config)
    
    print("\nFinal Test Results:")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {final_metrics['precision']:.4f}")
    print(f"  Recall: {final_metrics['recall']:.4f}")
    print(f"  F1 Score: {final_metrics['f1']:.4f}")
    print(f"  ROC-AUC: {final_metrics['roc_auc']:.4f}")
    
    print(f"\nBest Test Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    # Confusion matrix
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(f"  {cm}")
    
    # Sample predictions
    print("\n" + "="*80)
    print("SAMPLE PREDICTIONS")
    print("="*80 + "\n")
    
    sample_texts = [
        "This movie was absolutely fantastic! I loved every minute of it.",
        "Terrible film. Complete waste of time. Do not watch.",
        "It was okay, nothing special but not bad either.",
        "One of the best movies I've ever seen! Highly recommend!",
        "Boring and predictable. Very disappointed."
    ]
    
    model.eval()
    for i, text in enumerate(sample_texts, 1):
        encoding = tokenizer(
            text,
            add_special_tokens=True,
            max_length=config.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)[0]
            prediction = torch.argmax(logits, dim=1).item()
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = probabilities[prediction].item() * 100
        
        print(f"{i}. Text: {text}")
        print(f"   Prediction: {sentiment} (Confidence: {confidence:.2f}%)")
        print()
    
    print("="*80)
    print("FINE-TUNING COMPLETE!")
    print("="*80)
    print(f"\nModel saved to: {Path(config.save_dir).absolute()}")
    print(f"Best accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print()


if __name__ == "__main__":
    main()