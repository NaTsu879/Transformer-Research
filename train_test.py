# train_test.py - FIXED VERSION FOR UPDATED model_updated.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import BertModel, BertTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from tqdm import tqdm

from model_updated import build_bert


# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# CONFIG
MAX_LEN = 512
BATCH_SIZE = 8
EPOCHS = 4
LR = 2e-5
D_MODEL = 768
N_LAYERS = 12
N_HEADS = 12
D_FF = 3072 
VOCAB_SIZE = 30522
TYPE_VOCAB_SIZE = 2
PAD_TOKEN_ID = 0


# LOAD IMDB DATASET
print("Loading IMDB dataset...")
dataset = load_dataset("imdb")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

dataset = dataset.map(tokenize, batched=True)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

train_loader = DataLoader(dataset["train"], batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset["test"], batch_size=BATCH_SIZE)


# BUILD BERT MODEL
print("\n" + "="*80)
print("BUILDING BERT MODEL")
print("="*80 + "\n")


# CRITICAL: Use 'standard' attention for weight transfer to work properly!
bert_model = build_bert(
    src_vocab_size=VOCAB_SIZE,
    src_seq_len=MAX_LEN,
    d_model=D_MODEL,
    N=N_LAYERS,
    h=N_HEADS,
    d_ff=D_FF,
    type_vocab_size=TYPE_VOCAB_SIZE,
    pad_token_id=PAD_TOKEN_ID,
    attention_type="standard"  # MUST use 'standard' for pretrained weights!
).to(device)

"""
bert_model = build_bert(
    src_vocab_size=VOCAB_SIZE,
    src_seq_len=MAX_LEN,
    d_model=D_MODEL,
    N=N_LAYERS,
    h=N_HEADS,
    d_ff=D_FF,
    type_vocab_size=TYPE_VOCAB_SIZE,
    pad_token_id=PAD_TOKEN_ID,
    attention_type="bigbird",
    attention_config={
        'block_size': 16,          # Size of each block (b)
        'window_size': 3,          # Number of neighboring blocks to attend to (w)
        'num_global_tokens': 1,    # Number of global blocks (g)
        'num_random_tokens': 3     # Number of random blocks to sample (r)
    }
).to(device)
"""


print("✓ BERT model created successfully!")


# CLASSIFIER
class BERTClassifier(nn.Module):
    def __init__(self, bert_model, num_labels=2):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(D_MODEL, num_labels)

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


# MODEL DECLARATION
print("Initializing classifier...")
classifier_model = BERTClassifier(bert_model, num_labels=2).to(device)

total_params = sum(p.numel() for p in classifier_model.parameters())
trainable_params = sum(p.numel() for p in classifier_model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


# LOAD PRETRAINED BERT WEIGHTS
print("\n" + "="*80)
print("TRANSFERRING PRETRAINED WEIGHTS")
print("="*80 + "\n")

print("Loading pretrained BERT from HuggingFace...")
pretrained_bert = BertModel.from_pretrained("bert-base-uncased")

print("Transferring weights...")

# Transfer embeddings
classifier_model.bert.embeddings.word_embeddings.weight.data.copy_(
    pretrained_bert.embeddings.word_embeddings.weight.data
)
classifier_model.bert.embeddings.position_embeddings.weight.data.copy_(
    pretrained_bert.embeddings.position_embeddings.weight.data
)
classifier_model.bert.embeddings.token_type_embeddings.weight.data.copy_(
    pretrained_bert.embeddings.token_type_embeddings.weight.data
)
classifier_model.bert.embeddings.LayerNorm.weight.data.copy_(
    pretrained_bert.embeddings.LayerNorm.weight.data
)
classifier_model.bert.embeddings.LayerNorm.bias.data.copy_(
    pretrained_bert.embeddings.LayerNorm.bias.data
)

# Transfer encoder layers
print("Transferring encoder layers...")
for i, pretrained_layer in enumerate(pretrained_bert.encoder.layer):
    our_layer = classifier_model.bert.encoder.layers[i]
    
    # Transfer attention weights (Q, K, V)
    if hasattr(our_layer.self_attention_block, 'w_q'):
        our_layer.self_attention_block.w_q.weight.data.copy_(
            pretrained_layer.attention.self.query.weight.data
        )
        our_layer.self_attention_block.w_q.bias.data.copy_(
            pretrained_layer.attention.self.query.bias.data
        )
        
        our_layer.self_attention_block.w_k.weight.data.copy_(
            pretrained_layer.attention.self.key.weight.data
        )
        our_layer.self_attention_block.w_k.bias.data.copy_(
            pretrained_layer.attention.self.key.bias.data
        )
        
        our_layer.self_attention_block.w_v.weight.data.copy_(
            pretrained_layer.attention.self.value.weight.data
        )
        our_layer.self_attention_block.w_v.bias.data.copy_(
            pretrained_layer.attention.self.value.bias.data
        )
        
        # NOTE: w_o no longer exists in multihead_attentionblock
        # The output projection is now in attention_output_dense (below)
    else:
        raise ValueError(
            f"Layer {i}: Cannot transfer pretrained BERT weights to non-standard attention mechanism! "
            f"Found {type(our_layer.self_attention_block).__name__}. "
            f"You must use attention_type='standard' to load pretrained BERT weights."
        )
    
    # Transfer attention output dense layer (this is now the ONLY output projection)
    our_layer.attention_output_dense.weight.data.copy_(
        pretrained_layer.attention.output.dense.weight.data
    )
    our_layer.attention_output_dense.bias.data.copy_(
        pretrained_layer.attention.output.dense.bias.data
    )
    
    # FIXED: Transfer attention LayerNorm (now uses nn.LayerNorm with 'weight')
    our_layer.attention_output_LayerNorm.weight.data.copy_(
        pretrained_layer.attention.output.LayerNorm.weight.data
    )
    our_layer.attention_output_LayerNorm.bias.data.copy_(
        pretrained_layer.attention.output.LayerNorm.bias.data
    )
    
    # Transfer feed-forward layers
    our_layer.feed_forward_block.linear_1.weight.data.copy_(
        pretrained_layer.intermediate.dense.weight.data
    )
    our_layer.feed_forward_block.linear_1.bias.data.copy_(
        pretrained_layer.intermediate.dense.bias.data
    )
    
    our_layer.feed_forward_block.linear_2.weight.data.copy_(
        pretrained_layer.output.dense.weight.data
    )
    our_layer.feed_forward_block.linear_2.bias.data.copy_(
        pretrained_layer.output.dense.bias.data
    )
    
    # FIXED: Transfer feed-forward LayerNorm (now uses nn.LayerNorm with 'weight')
    our_layer.ff_output_LayerNorm.weight.data.copy_(
        pretrained_layer.output.LayerNorm.weight.data
    )
    our_layer.ff_output_LayerNorm.bias.data.copy_(
        pretrained_layer.output.LayerNorm.bias.data
    )

# Transfer pooler weights
classifier_model.bert.pooler.dense.weight.data.copy_(
    pretrained_bert.pooler.dense.weight.data
)
classifier_model.bert.pooler.dense.bias.data.copy_(
    pretrained_bert.pooler.dense.bias.data
)

print("✓ Weight transfer complete!")
print("  - All 12 encoder layers transferred successfully")
print("  - Classifier head initialized randomly (will be trained)")


# TRAINING SETUP
optimizer = optim.AdamW(classifier_model.parameters(), lr=LR, eps=1e-8, weight_decay=0.01)

# Learning rate scheduler with linear warmup and decay
total_steps = len(train_loader) * EPOCHS
warmup_steps = 500
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda step: min(1.0, step / warmup_steps) if step < warmup_steps 
                          else max(0.0, (total_steps - step) / (total_steps - warmup_steps))
)

print("\n" + "="*80)
print("TRAINING CONFIGURATION")
print("="*80)
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LR}")
print(f"Epochs: {EPOCHS}")
print(f"Total training steps: {total_steps}")
print(f"Warmup steps: {warmup_steps}")


# TRAIN LOOP
print("\n" + "="*80)
print("STARTING TRAINING")
print("="*80 + "\n")

best_test_accuracy = 0.0

for epoch in range(EPOCHS):
    # TRAINING
    classifier_model.train()
    total_loss = 0
    train_preds = []
    train_labels = []
    
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
    
    for batch in loop:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        # Forward pass
        loss, outputs = classifier_model(input_ids, attention_mask=mask, labels=labels)

        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(classifier_model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_labels.extend(labels.cpu().numpy())
        
        # Calculate running accuracy
        running_accuracy = accuracy_score(train_labels, train_preds)
        
        # Update progress bar
        loop.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{running_accuracy:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}"
        )
    
    # Calculate epoch metrics
    epoch_loss = total_loss / len(train_loader)
    epoch_accuracy = accuracy_score(train_labels, train_preds)
    
    print(f"\nEpoch {epoch+1} Training Summary:")
    print(f"  Average Loss: {epoch_loss:.4f}")
    print(f"  Training Accuracy: {epoch_accuracy:.4f}")
    
    # EVALUATION
    classifier_model.eval()
    
    test_preds = []
    test_labels = []
    test_loss = 0
    
    with torch.no_grad():
        loop = tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Test]")
        for batch in loop:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            loss, outputs = classifier_model(input_ids, attention_mask=mask, labels=labels)
            
            test_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            
            # Calculate running accuracy
            running_accuracy = accuracy_score(test_labels, test_preds)
            loop.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{running_accuracy:.4f}"
            )
    
    test_epoch_loss = test_loss / len(test_loader)
    test_accuracy = accuracy_score(test_labels, test_preds)
    
    print(f"Epoch {epoch+1} Test Summary:")
    print(f"  Test Loss: {test_epoch_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f}")
    
    if test_accuracy > best_test_accuracy:
        best_test_accuracy = test_accuracy
        print(f"  ✓ New best test accuracy!")
    
    print()


# FINAL EVALUATION
print("="*80)
print("FINAL EVALUATION ON TEST SET")
print("="*80 + "\n")

classifier_model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    loop = tqdm(test_loader, desc="Final Testing")
    for batch in loop:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = classifier_model(input_ids, attention_mask=mask)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

# Calculate metrics
accuracy = accuracy_score(all_labels, all_preds)
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary")
roc_auc = roc_auc_score(all_labels, all_probs)
conf_matrix = confusion_matrix(all_labels, all_preds)

print("\n" + "="*80)
print("IMDB TEST SET RESULTS")
print("="*80)
print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"\nBest Test Accuracy: {best_test_accuracy:.4f} ({best_test_accuracy*100:.2f}%)")
print("\nConfusion Matrix:")
print(conf_matrix)
print("="*80)


# SAMPLE PREDICTIONS
print("\n" + "="*80)
print("SAMPLE PREDICTIONS")
print("="*80 + "\n")

classifier_model.eval()

sample_texts = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film. Complete waste of time. Do not watch.",
    "It was okay, nothing special but not bad either.",
    "One of the best movies I've ever seen! Highly recommend!",
    "Boring and predictable. Very disappointed."
]

for i, text in enumerate(sample_texts, 1):
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        logits = classifier_model(input_ids, attention_mask)
        prediction = torch.argmax(logits, dim=1).item()
        probabilities = torch.softmax(logits, dim=1)[0]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = probabilities[prediction].item() * 100
    
    print(f"{i}. Text: {text}")
    print(f"   Prediction: {sentiment} (Confidence: {confidence:.2f}%)")
    print()