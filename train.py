import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel as HFBertModel
import numpy as np
from tqdm import tqdm
import os
from datasets import load_dataset
from bert import create_bert_base_uncased, BERTForSequenceClassification

# ============================================================================
# WEIGHT TRANSFER FUNCTIONS
# ============================================================================

def transfer_weights_from_huggingface(our_model, hf_model_name='bert-base-uncased'):
    """
    Transfer weights from HuggingFace BERT to our custom BERT implementation
    
    Args:
        our_model: Our custom BERT model (BERTModel or any BERT variant)
        hf_model_name: HuggingFace model name to load from
    """
    print(f"\n{'='*80}")
    print(f"TRANSFERRING WEIGHTS FROM HUGGINGFACE: {hf_model_name}")
    print(f"{'='*80}\n")
    
    # Load HuggingFace BERT model
    print("Loading HuggingFace BERT model...")
    hf_model = HFBertModel.from_pretrained(hf_model_name)
    hf_state_dict = hf_model.state_dict()
    
    # Get our model's BERT base (handling different model types)
    if hasattr(our_model, 'bert'):
        our_bert = our_model.bert
    else:
        our_bert = our_model
    
    our_state_dict = our_bert.state_dict()
    
    # Create mapping between HuggingFace and our implementation
    weight_map = {
        # Embeddings
        'embeddings.word_embeddings.weight': 'embeddings.word_embeddings.weight',
        'embeddings.position_embeddings.weight': 'embeddings.position_embeddings.weight',
        'embeddings.token_type_embeddings.weight': 'embeddings.token_type_embeddings.weight',
        'embeddings.LayerNorm.weight': 'embeddings.LayerNorm.weight',
        'embeddings.LayerNorm.bias': 'embeddings.LayerNorm.bias',
        
        # Pooler
        'pooler.dense.weight': 'pooler.dense.weight',
        'pooler.dense.bias': 'pooler.dense.bias',
    }
    
    # Add encoder layer mappings
    num_layers = 12  # BERT-base has 12 layers
    for i in range(num_layers):
        layer_map = {
            # Self-attention
            f'encoder.layer.{i}.attention.self.query.weight': f'encoder.layer.{i}.attention.self.query.weight',
            f'encoder.layer.{i}.attention.self.query.bias': f'encoder.layer.{i}.attention.self.query.bias',
            f'encoder.layer.{i}.attention.self.key.weight': f'encoder.layer.{i}.attention.self.key.weight',
            f'encoder.layer.{i}.attention.self.key.bias': f'encoder.layer.{i}.attention.self.key.bias',
            f'encoder.layer.{i}.attention.self.value.weight': f'encoder.layer.{i}.attention.self.value.weight',
            f'encoder.layer.{i}.attention.self.value.bias': f'encoder.layer.{i}.attention.self.value.bias',
            
            # Self-attention output
            f'encoder.layer.{i}.attention.output.dense.weight': f'encoder.layer.{i}.attention.output.dense.weight',
            f'encoder.layer.{i}.attention.output.dense.bias': f'encoder.layer.{i}.attention.output.dense.bias',
            f'encoder.layer.{i}.attention.output.LayerNorm.weight': f'encoder.layer.{i}.attention.output.LayerNorm.weight',
            f'encoder.layer.{i}.attention.output.LayerNorm.bias': f'encoder.layer.{i}.attention.output.LayerNorm.bias',
            
            # Intermediate (feed-forward)
            f'encoder.layer.{i}.intermediate.dense.weight': f'encoder.layer.{i}.intermediate.dense.weight',
            f'encoder.layer.{i}.intermediate.dense.bias': f'encoder.layer.{i}.intermediate.dense.bias',
            
            # Output (feed-forward)
            f'encoder.layer.{i}.output.dense.weight': f'encoder.layer.{i}.output.dense.weight',
            f'encoder.layer.{i}.output.dense.bias': f'encoder.layer.{i}.output.dense.bias',
            f'encoder.layer.{i}.output.LayerNorm.weight': f'encoder.layer.{i}.output.LayerNorm.weight',
            f'encoder.layer.{i}.output.LayerNorm.bias': f'encoder.layer.{i}.output.LayerNorm.bias',
        }
        weight_map.update(layer_map)
    
    # Transfer weights
    transferred = 0
    missing = 0
    
    print("Transferring weights...")
    for hf_key, our_key in tqdm(weight_map.items(), desc="Weight Transfer"):
        if hf_key in hf_state_dict and our_key in our_state_dict:
            our_state_dict[our_key].copy_(hf_state_dict[hf_key])
            transferred += 1
        else:
            missing += 1
            if hf_key not in hf_state_dict:
                print(f"  Warning: {hf_key} not found in HuggingFace model")
            if our_key not in our_state_dict:
                print(f"  Warning: {our_key} not found in our model")
    
    # Load the transferred weights back to our model
    our_bert.load_state_dict(our_state_dict)
    
    print(f"\n✓ Weight transfer complete!")
    print(f"  - Transferred: {transferred} weights")
    print(f"  - Missing: {missing} weights")
    
    # The classifier head will be randomly initialized for fine-tuning
    if hasattr(our_model, 'classifier'):
        print(f"  - Classifier head initialized randomly (will be trained)")
    
    return our_model


# ============================================================================
# IMDB DATASET
# ============================================================================

class IMDBDataset(Dataset):
    """
    IMDB Dataset wrapper for PyTorch
    """
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


def load_imdb_data(tokenizer, max_length=512, num_train_samples=None, num_test_samples=None):
    """
    Load and prepare IMDB dataset
    
    Args:
        tokenizer: BERT tokenizer
        max_length: Maximum sequence length
        num_train_samples: Number of training samples (None for all)
        num_test_samples: Number of test samples (None for all)
    
    Returns:
        train_dataset, test_dataset
    """
    print(f"\n{'='*80}")
    print("LOADING IMDB DATASET")
    print(f"{'='*80}\n")
    
    # Load IMDB dataset from HuggingFace
    print("Downloading IMDB dataset...")
    dataset = load_dataset('imdb')
    
    # Extract train and test data
    train_texts = dataset['train']['text']
    train_labels = dataset['train']['label']
    test_texts = dataset['test']['text']
    test_labels = dataset['test']['label']
    
    # Limit samples if specified (for faster training/testing)
    if num_train_samples:
        train_texts = train_texts[:num_train_samples]
        train_labels = train_labels[:num_train_samples]
        print(f"Using {num_train_samples} training samples")
    else:
        print(f"Using all {len(train_texts)} training samples")
    
    if num_test_samples:
        test_texts = test_texts[:num_test_samples]
        test_labels = test_labels[:num_test_samples]
        print(f"Using {num_test_samples} test samples")
    else:
        print(f"Using all {len(test_texts)} test samples")
    
    # Create datasets
    print("\nTokenizing data...")
    train_dataset = IMDBDataset(train_texts, train_labels, tokenizer, max_length)
    test_dataset = IMDBDataset(test_texts, test_labels, tokenizer, max_length)
    
    print(f"✓ Dataset loaded successfully!")
    print(f"  - Train samples: {len(train_dataset)}")
    print(f"  - Test samples: {len(test_dataset)}")
    
    return train_dataset, test_dataset


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """
    Train for one epoch
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch in progress_bar:
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        loss, logits = model(input_ids, attention_mask, labels=labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Calculate accuracy
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        
        # Update metrics
        total_loss += loss.item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def evaluate(model, dataloader, device, desc="Eval"):
    """
    Evaluate the model
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc=desc)
    
    with torch.no_grad():
        for batch in progress_bar:
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            loss, logits = model(input_ids, attention_mask, labels=labels)
            
            # Calculate accuracy
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            # Update metrics
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    # ========================================================================
    # CONFIGURATION
    # ========================================================================
    
    config = {
        'model_name': 'bert-base-uncased',
        'num_labels': 2,  # Binary classification (positive/negative)
        'max_length': 512,
        'batch_size': 8,
        'num_epochs': 1,
        'learning_rate': 2e-5,
        'warmup_steps': 500,
        'num_train_samples': None,  # Use None for all samples, or specify a number
        'num_test_samples': None,   # Use None for all samples, or specify a number
        'save_dir': './saved_models',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        #'attention_type': 'standard',  # Options: 'standard', 'bigbird'
        #'attention_config': None,      # Additional config for attention
        
        # Example BigBird configuration:
         'attention_type': 'bigbird',
         'attention_config': {
             'block_size': 16,
             'window_size': 3,
             'num_global_tokens': 1,
             'num_random_tokens': 3
         }
    }
    
    print(f"\n{'='*80}")
    print("BERT FINE-TUNING ON IMDB DATASET")
    print(f"{'='*80}\n")
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # ========================================================================
    # LOAD TOKENIZER
    # ========================================================================
    
    print(f"\nLoading tokenizer: {config['model_name']}...")
    tokenizer = BertTokenizer.from_pretrained(config['model_name'])
    print("✓ Tokenizer loaded!")
    
    # ========================================================================
    # LOAD DATASET
    # ========================================================================
    
    train_dataset, test_dataset = load_imdb_data(
        tokenizer,
        max_length=config['max_length'],
        num_train_samples=config['num_train_samples'],
        num_test_samples=config['num_test_samples']
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2
    )
    
    # ========================================================================
    # CREATE MODEL
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("CREATING MODEL")
    print(f"{'='*80}\n")
    
    # Create our custom BERT model for classification
    print("Creating custom BERT model for sequence classification...")
    model = create_bert_base_uncased('classification', num_labels=config['num_labels'])
    
    # Transfer weights from HuggingFace pretrained BERT
    model = transfer_weights_from_huggingface(model, config['model_name'])
    
    # Move to device
    model = model.to(config['device'])
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # ========================================================================
    # SETUP OPTIMIZER AND SCHEDULER
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("SETTING UP OPTIMIZER")
    print(f"{'='*80}\n")
    
    # Optimizer (AdamW with weight decay)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        eps=1e-8,
        weight_decay=0.01
    )
    
    # Learning rate scheduler (linear warmup and decay)
    total_steps = len(train_loader) * config['num_epochs']
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=total_steps
    )
    
    print(f"Optimizer: AdamW")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Total training steps: {total_steps}")
    
    # ========================================================================
    # TRAINING LOOP
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("STARTING TRAINING")
    print(f"{'='*80}\n")
    
    best_accuracy = 0.0
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    
    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, config['device'], epoch
        )
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        
        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, config['device'], f"Epoch {epoch} [Test]")
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
        # Save best model
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            save_path = os.path.join(config['save_dir'], 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': test_acc,
                'test_loss': test_loss,
            }, save_path)
            print(f"✓ Best model saved! (Test Acc: {test_acc:.2f}%)")
    
    # ========================================================================
    # FINAL RESULTS
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE!")
    print(f"{'='*80}\n")
    
    print("Training Summary:")
    print(f"  Best Test Accuracy: {best_accuracy:.2f}%")
    print(f"  Final Train Loss: {train_losses[-1]:.4f}")
    print(f"  Final Train Accuracy: {train_accuracies[-1]:.2f}%")
    print(f"  Final Test Loss: {test_losses[-1]:.4f}")
    print(f"  Final Test Accuracy: {test_accuracies[-1]:.2f}%")
    
    print(f"\nModel saved to: {config['save_dir']}")
    
    # ========================================================================
    # SAVE TRAINING HISTORY
    # ========================================================================
    
    history = {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_losses': test_losses,
        'test_accuracies': test_accuracies,
        'config': config
    }
    
    history_path = os.path.join(config['save_dir'], 'training_history.pt')
    torch.save(history, history_path)
    print(f"Training history saved to: {history_path}")
    
    # ========================================================================
    # TEST PREDICTIONS (OPTIONAL)
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("SAMPLE PREDICTIONS")
    print(f"{'='*80}\n")
    
    model.eval()
    
    sample_texts = [
        "This movie was absolutely fantastic! I loved every minute of it.",
        "Terrible film. Complete waste of time. Do not watch.",
        "It was okay, nothing special but not bad either.",
        "One of the best movies I've ever seen! Highly recommend!",
        "Boring and predictable. Very disappointed."
    ]
    
    for i, text in enumerate(sample_texts, 1):
        # Tokenize
        encoding = tokenizer(
            text,
            add_special_tokens=True,
            max_length=config['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(config['device'])
        attention_mask = encoding['attention_mask'].to(config['device'])
        
        # Predict
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            prediction = torch.argmax(logits, dim=1).item()
            probabilities = torch.softmax(logits, dim=1)[0]
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = probabilities[prediction].item() * 100
        
        print(f"{i}. Text: {text}")
        print(f"   Prediction: {sentiment} (Confidence: {confidence:.2f}%)")
        print()


# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def load_and_predict(text, model_path, device='cuda'):
    """
    Load a trained model and make predictions
    
    Args:
        text: Input text to classify
        model_path: Path to saved model checkpoint
        device: Device to run on
    
    Returns:
        prediction, confidence
    """
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Create model
    model = create_bert_base_uncased('classification', num_labels=2)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Tokenize
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        prediction = torch.argmax(logits, dim=1).item()
        probabilities = torch.softmax(logits, dim=1)[0]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = probabilities[prediction].item()
    
    return sentiment, confidence


if __name__ == "__main__":
    main()