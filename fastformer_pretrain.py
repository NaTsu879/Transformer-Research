"""
FastFormer Pre-Training (MLM) + Fine-Tuning (IMDB Sentiment)
=============================================================
Full BERT-base config (12 layers, d_model=768, ~110M params)
Target: 93%+ IMDB accuracy  (paper reports 93.5%)
Optimized for RTX 4060 Laptop GPU 8.6GB VRAM

═══════════════════════════════════════════════════════════
WHY THE FIRST RUN ONLY REACHED 67.6%  — ROOT CAUSES FIXED
═══════════════════════════════════════════════════════════

PRETRAINING ISSUES (→ bad representations):
  ✗ Only 15k gradient steps, loss still at 6.89
      Well-trained BERT reaches ~1.5–2.0; random baseline is ~10.3
  ✗ No LR warmup — large early updates damage early training
  ✗ No weight tying — MLM decoder and word embeddings were independent,
      doubling parameters wastefully and losing 24M param regularization
  ✗ max_samples=100k sentences capped the dataset
  ✗ CosineAnnealingLR over 15k steps barely moved the LR

FINE-TUNING ISSUES (→ slow convergence):
  ✗ Epoch 1 fully frozen → wasted epoch at 50% (random chance)
  ✗ Gradual unfreeze spread over epochs wastes training time
  ✗ No LR warmup — fine-tuning LR too large at step 0
  ✗ No layer-wise LR decay — all 12 layers got identical LR;
      lower layers (general features) need smaller updates
  ✗ CosineAnnealingLR restarted fresh each epoch, breaking the schedule

═══════════════════════════════════════════════════════════
ALL FIXES APPLIED IN THIS VERSION
═══════════════════════════════════════════════════════════

PRETRAINING:
  ✓ 100k gradient steps (vs 15k) — ~6.7x more training
      At ~6.79 it/s with batch=4: ~4 hours total, target loss <2.5
  ✓ Linear warmup for first 10k steps then cosine decay to 0
  ✓ Weight tying: MLMHead.decoder.weight = embeddings.word_embeddings.weight
      Saves 24M params, forces consistent representations, standard in BERT
  ✓ Full WikiText-103 train split (~1.8M sentences, no max_samples cap)
  ✓ Whole-word masking: mask all subword tokens of a word together
      (better linguistic signal than random subword masking)

FINE-TUNING:
  ✓ No freezing — all layers train from epoch 1
      With real pretrained weights this always beats gradual unfreezing
  ✓ Linear warmup (first 6% of steps) + linear decay to 0
      Standard BERT fine-tuning schedule from the original paper
  ✓ Layer-wise LR decay (LLRD): each lower layer gets LR x 0.9^depth
      Layer 12 (top): lr=2e-5, Layer 1 (bottom): lr=2e-5 x 0.9^11 ~= 6.3e-6
      Prevents overwriting general low-level features
  ✓ Single continuous schedule across all epochs (no per-epoch restart)
  ✓ weight_decay=0.01 only on weight matrices, NOT on biases/LayerNorm
      (decoupled weight decay — standard for BERT fine-tuning)

Usage:
  pip install torch transformers datasets tokenizers tqdm
  python fastformer_pretrain_finetune.py
"""

import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from datasets import load_dataset
from tqdm import tqdm

torch.backends.cudnn.benchmark = True

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    # ── Full BERT-base architecture ──────────────────────────────────────────
    vocab_size      = 30_522,
    d_model         = 768,
    n_heads         = 12,
    n_layers        = 12,
    d_ff            = 3072,
    max_seq_len     = 512,
    type_vocab_size = 2,
    pad_id          = 0,
    dropout         = 0.1,

    # ── Pre-training ─────────────────────────────────────────────────────────
    # 100k gradient steps x effective batch 32 = 3.2M token sequences seen
    # At ~1.8M WikiText sentences this is ~1.7 passes through the full dataset
    # Runtime estimate: ~4 hours on RTX 4060 Laptop at 6.79 it/s
    pretrain_batch_size  = 4,
    pretrain_accum_steps = 8,        # effective batch = 32
    pretrain_total_steps = 100_000,  # gradient update steps (not forward passes)
    pretrain_warmup_steps= 10_000,   # linear warmup for first 10%
    pretrain_lr          = 1e-4,     # peak LR after warmup
    mlm_prob             = 0.15,
    whole_word_masking   = True,     # mask all subwords of a word together
    pretrain_save_path   = "fastformer_pretrained.pt",

    # ── Fine-tuning (IMDB) ───────────────────────────────────────────────────
    # No freezing. Linear warmup + linear decay. LLRD.
    finetune_epochs      = 5,        # 5 epochs is standard for BERT on IMDB
    finetune_batch_size  = 4,
    finetune_accum_steps = 8,        # effective batch = 32
    finetune_lr          = 2e-5,     # peak LR at top layer
    finetune_llrd        = 0.9,      # layer-wise LR decay factor per layer
    finetune_warmup_frac = 0.06,     # warmup for first 6% of total ft steps
    finetune_max_len     = 512,
    finetune_save_path   = "fastformer_imdb.pt",

    # ── Hardware ─────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu",
    seed   = 42,
)

torch.manual_seed(CFG["seed"])
print(f"\n{'='*60}")
print(f"  Device  : {CFG['device']}")
if CFG["device"] == "cuda":
    print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"  Config  : BERT-base (d={CFG['d_model']}, L={CFG['n_layers']}, H={CFG['n_heads']})")
print(f"  Pretrain steps     : {CFG['pretrain_total_steps']:,} gradient updates")
print(f"  Eff. batch pretrain: {CFG['pretrain_batch_size'] * CFG['pretrain_accum_steps']}")
print(f"  Eff. batch finetune: {CFG['finetune_batch_size'] * CFG['finetune_accum_steps']}")
print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  FASTFORMER ATTENTION
# ─────────────────────────────────────────────────────────────────────────────
class FastformerAttention(nn.Module):
    """Additive attention O(N*d). No w_o — handled by EncoderBlock."""
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        assert d_model % h == 0
        self.h   = h
        self.d_k = d_model // h
        self.w_q       = nn.Linear(d_model, d_model)
        self.w_k       = nn.Linear(d_model, d_model)
        self.w_v       = nn.Linear(d_model, d_model)
        self.w_alpha_q = nn.Linear(d_model, d_model)
        self.w_alpha_k = nn.Linear(d_model, d_model)
        self.drop      = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B, N, _ = q.shape
        H, d_k  = self.h, self.d_k

        def proj_split(linear, x):
            return linear(x).view(B, N, H, d_k).transpose(1, 2)

        Q = proj_split(self.w_q, q)
        K = proj_split(self.w_k, k)
        V = proj_split(self.w_v, v)

        aq = self.w_alpha_q(q).view(B, N, H, d_k).transpose(1, 2)
        if mask is not None:
            bad = (mask == -10000.0)
            aq  = aq.masked_fill(bad.transpose(-1, -2).expand(B, H, N, 1), -10000.0)
        aq = self.drop(torch.softmax(aq, dim=2))

        global_q = (aq * Q).sum(dim=2, keepdim=True)

        ak = self.w_alpha_k(k).view(B, N, H, d_k).transpose(1, 2)
        if mask is not None:
            ak = ak.masked_fill(bad.transpose(-1, -2).expand(B, H, N, 1), -10000.0)
        ak = self.drop(torch.softmax(ak, dim=2))

        out = ak * (K * global_q) * V
        return out.transpose(1, 2).contiguous().view(B, N, H * d_k)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ENCODER BLOCK
# ─────────────────────────────────────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout):
        super().__init__()
        self.attn        = FastformerAttention(d_model, h, dropout)
        self.attn_dense  = nn.Linear(d_model, d_model)
        self.attn_norm   = nn.LayerNorm(d_model, eps=1e-12)
        self.attn_drop   = nn.Dropout(dropout)
        self.ffn_lin1    = nn.Linear(d_model, d_ff)
        self.ffn_lin2    = nn.Linear(d_ff, d_model)
        self.ff_norm     = nn.LayerNorm(d_model, eps=1e-12)
        self.ff_drop     = nn.Dropout(dropout)
        self.act_drop    = nn.Dropout(dropout)
        self.use_checkpoint = False

    def _forward(self, x, mask):
        a = self.attn_drop(self.attn_dense(self.attn(x, x, x, mask)))
        x = self.attn_norm(x + a)
        f = self.ff_drop(self.ffn_lin2(self.act_drop(F.gelu(self.ffn_lin1(x)))))
        return self.ff_norm(x + f)

    def forward(self, x, mask):
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, mask, use_reentrant=False
            )
        return self._forward(x, mask)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BERT EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────
class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, type_vocab_size, dropout, pad_id):
        super().__init__()
        self.word_embeddings       = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embeddings   = nn.Embedding(max_len, d_model)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, d_model)
        self.LayerNorm             = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout               = nn.Dropout(dropout)
        self.register_buffer("position_ids",
                             torch.arange(max_len).unsqueeze(0), persistent=False)
        self.register_buffer("token_type_ids",
                             torch.zeros(1, max_len, dtype=torch.long), persistent=False)

    def forward(self, input_ids, token_type_ids=None, position_ids=None):
        N = input_ids.size(1)
        if position_ids   is None:
            position_ids   = self.position_ids[:, :N]
        if token_type_ids is None:
            token_type_ids = self.token_type_ids[:, :N].expand(input_ids.size(0), -1)
        emb = (self.word_embeddings(input_ids)
               + self.position_embeddings(position_ids)
               + self.token_type_embeddings(token_type_ids))
        return self.dropout(self.LayerNorm(emb))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FASTFORMER BERT
# ─────────────────────────────────────────────────────────────────────────────
class FastformerBERT(nn.Module):
    def __init__(self, cfg: dict, use_gradient_checkpoint: bool = True):
        super().__init__()
        self.embeddings = BertEmbeddings(
            cfg["vocab_size"], cfg["d_model"], cfg["max_seq_len"],
            cfg["type_vocab_size"], cfg["dropout"], cfg["pad_id"]
        )
        self.encoder = nn.ModuleList([
            EncoderBlock(cfg["d_model"], cfg["n_heads"], cfg["d_ff"], cfg["dropout"])
            for _ in range(cfg["n_layers"])
        ])
        if use_gradient_checkpoint:
            for blk in self.encoder:
                blk.use_checkpoint = True

        self.pooler_dense = nn.Linear(cfg["d_model"], cfg["d_model"])
        self.pooler_act   = nn.Tanh()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def get_extended_mask(self, attention_mask):
        ext = attention_mask[:, None, None, :].to(dtype=torch.float32)
        return (1.0 - ext) * -10000.0

    def encode(self, input_ids, attention_mask=None, token_type_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask = self.get_extended_mask(attention_mask)
        x    = self.embeddings(input_ids, token_type_ids)
        for blk in self.encoder:
            x = blk(x, mask)
        return x

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        seq = self.encode(input_ids, attention_mask, token_type_ids)
        cls = self.pooler_act(self.pooler_dense(seq[:, 0]))
        return seq, cls


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MLM HEAD  (with weight tying)
# ─────────────────────────────────────────────────────────────────────────────
class MLMHead(nn.Module):
    """
    Weight tying: decoder.weight is SHARED with the input word embedding matrix.
    This is standard in BERT and saves 23.4M parameters while improving
    representations — the model learns that good input embeddings = good
    output predictions, forcing consistency.
    """
    def __init__(self, d_model: int, vocab_size: int, word_embedding_weight: nn.Parameter):
        super().__init__()
        self.dense      = nn.Linear(d_model, d_model)
        self.act        = nn.GELU()
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-12)
        # Tied weights: no separate parameter, just a reference
        self.decoder        = nn.Linear(d_model, vocab_size, bias=False)
        self.decoder.weight = word_embedding_weight   # weight tie
        self.decoder_bias   = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden_states):
        x = self.layer_norm(self.act(self.dense(hidden_states)))
        return self.decoder(x) + self.decoder_bias


# ─────────────────────────────────────────────────────────────────────────────
# 6.  SENTIMENT CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
class SentimentClassifier(nn.Module):
    def __init__(self, base_model: FastformerBERT, d_model: int, n_classes: int = 2):
        super().__init__()
        self.bert       = base_model
        self.drop       = nn.Dropout(0.1)
        self.classifier = nn.Linear(d_model, n_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        _, cls = self.bert(input_ids, attention_mask, token_type_ids)
        return self.classifier(self.drop(cls))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  DATASET HELPERS  (RAM-safe: shard-based, never allocates full dataset)
# ─────────────────────────────────────────────────────────────────────────────
#
# ROOT CAUSE OF SYSTEM CRASH ON 16GB WINDOWS RAM:
#   Tokenizing 1.8M sentences with padding="max_length" max_len=512 pt tensors:
#     input_ids:      1,800,000 × 512 × 4 bytes = 3.7 GB
#     attention_mask: 1,800,000 × 512 × 4 bytes = 3.7 GB
#     Total = ~7.4 GB allocated AT ONCE before training starts.
#   On Windows with OS + browser + Python already using 4-6 GB → OOM → crash.
#
# FIX: ShardedMLMDataset
#   - Splits WikiText into SHARD_SIZE chunks (default 50k sentences each)
#   - Tokenizes ONE shard at a time (~200 MB per shard)
#   - Saves each shard as a .pt file to disk (./wikitext_shards/)
#   - At runtime, loads one shard into RAM, serves batches from it,
#     then loads the next shard — peak RAM from dataset = ~200 MB at a time
#   - First run: builds shards (one-time cost, ~5 minutes)
#   - Subsequent runs: loads from disk instantly
#
# IMDBDataset is small (25k × 512 × 4 bytes × 2 = ~100 MB) and safe as-is.
# ─────────────────────────────────────────────────────────────────────────────

import os
import random as _random_module

SHARD_DIR  = "./wikitext_shards"
SHARD_SIZE = 50_000   # sentences per shard → ~200 MB RAM per shard


def build_shards(tokenizer, max_len=512, shard_dir=SHARD_DIR,
                 shard_size=SHARD_SIZE):
    """
    One-time preprocessing: tokenize WikiText-103 in chunks and save to disk.
    Each shard is a dict {"input_ids": LongTensor(N,512), "attention_mask": ...}
    saved as a .pt file. Total disk usage: ~7 GB (same as RAM was before).
    """
    os.makedirs(shard_dir, exist_ok=True)
    meta_path = os.path.join(shard_dir, "meta.pt")

    # Check if shards already exist
    if os.path.exists(meta_path):
        meta = torch.load(meta_path)
        print(f"  [Shards] Found {meta['n_shards']} existing shards in {shard_dir}/")
        print(f"           ({meta['total_samples']:,} total samples, "
              f"shard_size={meta['shard_size']})")
        return meta["n_shards"], meta["total_samples"]

    print(f"\n[Shards] Building WikiText-103 shards → {shard_dir}/")
    print(f"         Shard size: {shard_size:,} sentences  (~200 MB RAM per shard)")
    print(f"         This is a ONE-TIME cost. Subsequent runs load from disk.")

    raw   = load_dataset("wikitext", "wikitext-103-raw-v1",
                         split="train", trust_remote_code=True)
    texts = [r["text"] for r in raw if len(r["text"].strip()) > 20]
    print(f"         {len(texts):,} sentences total.")

    n_shards      = 0
    total_samples = 0

    for shard_idx in range(0, len(texts), shard_size):
        chunk = texts[shard_idx : shard_idx + shard_size]
        print(f"  Tokenizing shard {n_shards} "
              f"({shard_idx:,}–{shard_idx+len(chunk):,}) ...", end="", flush=True)

        enc = tokenizer(
            chunk,
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        # Save as int16 to halve disk/RAM usage (token IDs fit in 0–30521)
        shard = {
            "input_ids":      enc["input_ids"].to(torch.int16),
            "attention_mask": enc["attention_mask"].to(torch.int8),
        }
        shard_path = os.path.join(shard_dir, f"shard_{n_shards:04d}.pt")
        torch.save(shard, shard_path)

        total_samples += len(chunk)
        n_shards      += 1
        print(f" saved ({len(chunk):,} samples, "
              f"{os.path.getsize(shard_path)/1e6:.0f} MB)")

        # Explicitly free the chunk to keep RAM flat
        del enc, shard, chunk
        gc.collect()

    meta = {"n_shards": n_shards, "total_samples": total_samples,
            "shard_size": shard_size, "max_len": max_len}
    torch.save(meta, meta_path)
    print(f"\n  [Shards] Done. {n_shards} shards, {total_samples:,} total samples.")
    return n_shards, total_samples


class ShardedMLMDataset(Dataset):
    """
    RAM-safe MLM dataset for WikiText-103.

    Loads one shard at a time (~200 MB) instead of the full 7.4 GB.
    Supports whole-word masking and random masking identically to the
    original MLMDataset, just with shard-based storage.

    The DataLoader will call __getitem__ in shard order (when shuffle=False)
    or shuffled within the currently loaded shard (when using a sampler).
    For pretraining we shuffle globally via a shuffled index list.
    """
    def __init__(self, tokenizer, shard_dir=SHARD_DIR, mlm_prob=0.15,
                 whole_word_masking=True):
        self.tok         = tokenizer
        self.mlm_prob    = mlm_prob
        self.whole_word  = whole_word_masking
        self.mask_id     = tokenizer.mask_token_id
        self.vocab_sz    = tokenizer.vocab_size
        self.special_ids = {tokenizer.cls_token_id,
                            tokenizer.sep_token_id,
                            tokenizer.pad_token_id}
        self.shard_dir   = shard_dir

        meta = torch.load(os.path.join(shard_dir, "meta.pt"))
        self.n_shards      = meta["n_shards"]
        self.total_samples = meta["total_samples"]
        self.shard_size    = meta["shard_size"]

        # Build a flat index → (shard_idx, local_idx) map
        # We do this lazily: store shard boundaries only
        self._shard_sizes = []
        for s in range(self.n_shards):
            path = os.path.join(shard_dir, f"shard_{s:04d}.pt")
            d    = torch.load(path, map_location="cpu")
            self._shard_sizes.append(d["input_ids"].shape[0])
            del d
        # Prefix sums for O(log n) shard lookup
        self._shard_starts = [0]
        for sz in self._shard_sizes:
            self._shard_starts.append(self._shard_starts[-1] + sz)

        # Cache for currently loaded shard (load-on-demand)
        self._cache_shard_idx  = -1
        self._cache_input_ids  = None
        self._cache_attn_mask  = None

    def __len__(self):
        return self._shard_starts[-1]

    def _load_shard(self, shard_idx):
        if self._cache_shard_idx == shard_idx:
            return
        path = os.path.join(self.shard_dir, f"shard_{shard_idx:04d}.pt")
        d    = torch.load(path, map_location="cpu")
        # Cast back to int32/bool for indexing
        self._cache_input_ids  = d["input_ids"].to(torch.long)
        self._cache_attn_mask  = d["attention_mask"].to(torch.long)
        self._cache_shard_idx  = shard_idx
        del d
        gc.collect()

    def _global_to_local(self, idx):
        """Binary search to find (shard_idx, local_idx) for a global index."""
        lo, hi = 0, self.n_shards - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._shard_starts[mid + 1] <= idx:
                lo = mid + 1
            else:
                hi = mid
        return lo, idx - self._shard_starts[lo]

    def _whole_word_mask(self, ids):
        tokens    = self.tok.convert_ids_to_tokens(ids.tolist())
        word_spans, current = [], []
        for i, tok in enumerate(tokens):
            if ids[i].item() in self.special_ids:
                if current: word_spans.append(current); current = []
                continue
            if tok.startswith("##"):
                if current: current.append(i)
            else:
                if current: word_spans.append(current)
                current = [i]
        if current: word_spans.append(current)
        if not word_spans:
            return self._random_mask(ids)

        num_to_mask  = max(1, int(len(word_spans) * self.mlm_prob))
        masked_words = _random_module.sample(word_spans,
                                             min(num_to_mask, len(word_spans)))
        masked_idx   = [i for span in masked_words for i in span]
        labels       = torch.full(ids.shape, -100, dtype=torch.long)
        for i in masked_idx:
            labels[i] = ids[i]
            r = _random_module.random()
            if r < 0.8:
                ids[i] = self.mask_id
            elif r < 0.9:
                ids[i] = _random_module.randint(0, self.vocab_sz - 1)
        return ids, labels

    def _random_mask(self, ids):
        labels   = ids.clone()
        prob     = torch.full(ids.shape, self.mlm_prob)
        special  = torch.tensor([x.item() in self.special_ids for x in ids])
        prob[special] = 0.0
        masked   = torch.bernoulli(prob).bool()
        labels[~masked] = -100
        replace_mask = masked & (torch.rand(ids.shape) < 0.8)
        ids[replace_mask] = self.mask_id
        replace_rand = masked & ~replace_mask & (torch.rand(ids.shape) < 0.5)
        ids[replace_rand] = torch.randint(0, self.vocab_sz, (replace_rand.sum(),))
        return ids, labels

    def __getitem__(self, idx):
        shard_idx, local_idx = self._global_to_local(idx)
        self._load_shard(shard_idx)
        ids  = self._cache_input_ids[local_idx].clone()
        mask = self._cache_attn_mask[local_idx].clone()
        if self.whole_word:
            ids, labels = self._whole_word_mask(ids)
        else:
            ids, labels = self._random_mask(ids)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# Keep MLMDataset as an alias for backward compatibility with smoke_test.py
MLMDataset = ShardedMLMDataset


class IMDBDataset(Dataset):
    """
    IMDB is small: 25k × 512 × 4 bytes × 2 tensors = ~100 MB — safe in RAM.
    No sharding needed.
    """
    def __init__(self, tokenizer, split="train", max_len=512):
        print(f"\n[IMDB] Loading {split} split ...")
        raw = load_dataset("imdb", split=split, trust_remote_code=True)
        print(f"  Tokenizing {len(raw):,} examples ...")
        enc = tokenizer(
            raw["text"],
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        self.input_ids      = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels         = torch.tensor(raw["label"])

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


# ─────────────────────────────────────────────────────────────────────────────
# 8.  LR SCHEDULE HELPER
# ─────────────────────────────────────────────────────────────────────────────
def get_warmup_cosine_schedule(optimizer, warmup_steps, total_steps):
    """Linear warmup then cosine decay — standard BERT pretraining schedule."""
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  LLRD OPTIMIZER  (Layer-wise LR Decay for fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────
def build_llrd_optimizer(model: SentimentClassifier, base_lr: float,
                         decay: float = 0.9, weight_decay: float = 0.01):
    """
    Layer-wise Learning Rate Decay (LLRD):
      - Classifier head:   base_lr              (top, task-specific)
      - Pooler:            base_lr x decay^1
      - Encoder layer 11:  base_lr x decay^2    (closest to output)
      - Encoder layer 10:  base_lr x decay^3
      ...
      - Encoder layer 0:   base_lr x decay^13   (closest to input)
      - Embeddings:        base_lr x decay^14

    Lower layers encode general features that should not be overwritten.
    No weight decay on biases and LayerNorm — standard BERT practice.
    """
    no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias",
                "layer_norm.weight", "layer_norm.bias"}
    param_groups = []

    def add_group(named_params, lr):
        decay_p   = [p for n, p in named_params
                     if not any(nd in n for nd in no_decay) and p.requires_grad]
        nodecay_p = [p for n, p in named_params
                     if     any(nd in n for nd in no_decay) and p.requires_grad]
        if decay_p:
            param_groups.append({"params": decay_p,   "lr": lr,
                                  "weight_decay": weight_decay})
        if nodecay_p:
            param_groups.append({"params": nodecay_p, "lr": lr,
                                  "weight_decay": 0.0})

    # Top to bottom
    add_group(model.classifier.named_parameters(),       base_lr)
    add_group(model.bert.pooler_dense.named_parameters(),base_lr * (decay ** 1))

    n = len(model.bert.encoder)
    for i, layer in enumerate(reversed(model.bert.encoder)):
        add_group(layer.named_parameters(), base_lr * (decay ** (i + 2)))

    add_group(model.bert.embeddings.named_parameters(), base_lr * (decay ** (n + 2)))

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  PRE-TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def pretrain(cfg: dict):
    print("\n" + "="*60)
    print("  PHASE 1 — PRE-TRAINING (MLM, WikiText-103, full dataset)")
    print(f"  Target: {cfg['pretrain_total_steps']:,} gradient steps")
    print(f"  Warmup: {cfg['pretrain_warmup_steps']:,} steps")
    print("="*60)

    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")

    # Step 1: Build shards on disk (one-time, ~5 min). Safe on 16 GB RAM.
    # Each shard = 50k sentences x 512 tokens = ~200 MB. Total disk ~7 GB.
    # Skipped automatically if ./wikitext_shards/ already exists.
    build_shards(tok, max_len=cfg["max_seq_len"],
                 shard_dir=SHARD_DIR, shard_size=SHARD_SIZE)

    # Step 2: Stream one shard at a time — peak RAM from dataset ~200 MB
    dataset = ShardedMLMDataset(
        tok,
        shard_dir=SHARD_DIR,
        mlm_prob=cfg["mlm_prob"],
        whole_word_masking=cfg["whole_word_masking"],
    )
    print(f"\n  Dataset : {len(dataset):,} samples, "
          f"{dataset.n_shards} shards (peak RAM ~200 MB/shard)")

    # num_workers MUST be 0 on Windows — multiprocess workers each load their
    # own shard copy and exhaust RAM just as badly as the original approach.
    loader = DataLoader(
        dataset,
        batch_size=cfg["pretrain_batch_size"],
        shuffle=True,
        num_workers=0,      # MUST be 0 on Windows
        pin_memory=False,
        drop_last=True,
    )

    model  = FastformerBERT(cfg, use_gradient_checkpoint=True).to(cfg["device"])
    mlm_hd = MLMHead(
        cfg["d_model"], cfg["vocab_size"],
        model.embeddings.word_embeddings.weight   # weight tie
    ).to(cfg["device"])

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_mlm    = sum(p.numel() for p in mlm_hd.parameters() if p.requires_grad) / 1e6
    print(f"\n  BERT-base params : {n_params:.1f} M")
    print(f"  MLM head params  : {n_mlm:.1f} M  (tied — decoder not double-counted)")
    if cfg["device"] == "cuda":
        vram = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM after load  : {vram:.2f} GB")

    # Decoupled weight decay: NO decay on bias / LayerNorm
    no_decay   = {"bias", "LayerNorm.weight", "LayerNorm.bias"}
    all_named  = (list(model.named_parameters()) +
                  [(n, p) for n, p in mlm_hd.named_parameters()
                   if "decoder.weight" not in n])  # skip tied param
    optim = torch.optim.AdamW([
        {"params": [p for n, p in all_named
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.01},
        {"params": [p for n, p in all_named
                    if     any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ], lr=cfg["pretrain_lr"], betas=(0.9, 0.999), eps=1e-8)

    sched  = get_warmup_cosine_schedule(
        optim,
        warmup_steps=cfg["pretrain_warmup_steps"],
        total_steps =cfg["pretrain_total_steps"],
    )
    scaler = GradScaler()
    crit   = nn.CrossEntropyLoss(ignore_index=-100)

    global_step  = 0
    forward_step = 0
    running_loss = 0.0

    print(f"\n  Starting training loop ...")
    print(f"  Forward passes per gradient step: {cfg['pretrain_accum_steps']}")
    pbar = tqdm(total=cfg["pretrain_total_steps"], desc="Pretrain", unit="grad_step")

    model.train(); mlm_hd.train()
    optim.zero_grad(set_to_none=True)

    # Cycle through dataset until total_steps reached
    while global_step < cfg["pretrain_total_steps"]:
        for batch in loader:
            if global_step >= cfg["pretrain_total_steps"]:
                break

            ids    = batch["input_ids"].to(cfg["device"])
            mask   = batch["attention_mask"].to(cfg["device"])
            labels = batch["labels"].to(cfg["device"])

            with autocast():
                seq_out, _ = model(ids, mask)
                logits      = mlm_hd(seq_out)
                loss        = crit(logits.view(-1, cfg["vocab_size"]),
                                   labels.view(-1))
                loss        = loss / cfg["pretrain_accum_steps"]

            scaler.scale(loss).backward()
            forward_step += 1

            if forward_step % cfg["pretrain_accum_steps"] == 0:
                scaler.unscale_(optim)
                grad_params = [p for p in
                               list(model.parameters()) + list(mlm_hd.parameters())
                               if p.requires_grad]
                nn.utils.clip_grad_norm_(grad_params, 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                optim.zero_grad(set_to_none=True)
                global_step  += 1
                running_loss += loss.item() * cfg["pretrain_accum_steps"]

                avg_loss = running_loss / global_step
                lr_now   = sched.get_last_lr()[0]
                pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr_now:.2e}")
                pbar.update(1)

                # Checkpoint every 10k steps
                if global_step % 10_000 == 0:
                    print(f"\n  [Step {global_step:,}] avg_loss={avg_loss:.4f} "
                          f"lr={lr_now:.2e}")
                    torch.save({
                        "model_state": model.state_dict(),
                        "mlm_state":   mlm_hd.state_dict(),
                        "cfg":         cfg,
                        "global_step": global_step,
                        "avg_loss":    avg_loss,
                    }, cfg["pretrain_save_path"])

        if cfg["device"] == "cuda":
            torch.cuda.empty_cache()
            gc.collect()

    pbar.close()
    final_loss = running_loss / max(1, global_step)
    print(f"\n  Pretraining done | steps={global_step:,} | avg loss={final_loss:.4f}")
    print(f"  (Target for good fine-tuning: loss < 2.5)")

    torch.save({
        "model_state": model.state_dict(),
        "mlm_state":   mlm_hd.state_dict(),
        "cfg":         cfg,
        "global_step": global_step,
        "avg_loss":    final_loss,
    }, cfg["pretrain_save_path"])
    print(f"  Saved -> {cfg['pretrain_save_path']}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 11.  FINE-TUNING
# ─────────────────────────────────────────────────────────────────────────────
def finetune(cfg: dict, base_model: FastformerBERT = None):
    print("\n" + "="*60)
    print("  PHASE 2 — FINE-TUNING (IMDB Sentiment, target >= 93%)")
    print("="*60)

    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")

    if base_model is None:
        print(f"\n  Loading pretrained weights from {cfg['pretrain_save_path']} ...")
        base_model = FastformerBERT(cfg, use_gradient_checkpoint=False)
        ckpt       = torch.load(cfg["pretrain_save_path"], map_location="cpu")
        base_model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded checkpoint (step={ckpt.get('global_step','?')}, "
              f"loss={ckpt.get('avg_loss', float('nan')):.4f})")
    else:
        # Disable gradient checkpointing for fine-tuning (faster, same VRAM at seq=512)
        for blk in base_model.encoder:
            blk.use_checkpoint = False

    # NO freezing — all layers train from step 1
    clf = SentimentClassifier(base_model, cfg["d_model"], n_classes=2).to(cfg["device"])

    train_ds = IMDBDataset(tok, "train", max_len=cfg["finetune_max_len"])
    test_ds  = IMDBDataset(tok, "test",  max_len=cfg["finetune_max_len"])
    train_ld = DataLoader(train_ds, batch_size=cfg["finetune_batch_size"],
                          shuffle=True, num_workers=0, pin_memory=False)
    test_ld  = DataLoader(test_ds,  batch_size=cfg["finetune_batch_size"] * 2,
                          num_workers=0, pin_memory=False)

    steps_per_epoch = len(train_ld) // cfg["finetune_accum_steps"]
    total_ft_steps  = steps_per_epoch * cfg["finetune_epochs"]
    warmup_steps    = max(1, int(total_ft_steps * cfg["finetune_warmup_frac"]))

    print(f"\n  Steps/epoch : {steps_per_epoch:,}")
    print(f"  Total steps : {total_ft_steps:,}")
    print(f"  Warmup steps: {warmup_steps:,}")
    print(f"  LLRD factor : {cfg['finetune_llrd']}  (per layer from top)")
    print(f"  Top LR      : {cfg['finetune_lr']:.1e}  |  "
          f"Bottom emb LR: {cfg['finetune_lr'] * cfg['finetune_llrd']**(cfg['n_layers']+2):.2e}")

    # LLRD optimizer
    optim = build_llrd_optimizer(clf, cfg["finetune_lr"], decay=cfg["finetune_llrd"])

    # Single linear warmup + linear decay spanning ALL epochs — never restarted
    sched = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps   = warmup_steps,
        num_training_steps = total_ft_steps,
    )
    scaler       = GradScaler()
    crit         = nn.CrossEntropyLoss()
    best_test_acc = 0.0
    ft_step       = 0

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        clf.train()
        total, correct = 0, 0
        running_loss   = 0.0
        optim.zero_grad(set_to_none=True)

        pbar = tqdm(train_ld, desc=f"FT Epoch {epoch}/{cfg['finetune_epochs']}")
        for step, batch in enumerate(pbar):
            ids    = batch["input_ids"].to(cfg["device"])
            mask   = batch["attention_mask"].to(cfg["device"])
            labels = batch["labels"].to(cfg["device"])

            with autocast():
                logits = clf(ids, mask)
                loss   = crit(logits, labels) / cfg["finetune_accum_steps"]

            scaler.scale(loss).backward()

            if (step + 1) % cfg["finetune_accum_steps"] == 0:
                scaler.unscale_(optim)
                nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                optim.zero_grad(set_to_none=True)
                ft_step += 1

            preds        = logits.argmax(dim=-1)
            correct     += (preds == labels).sum().item()
            total       += labels.size(0)
            running_loss += loss.item() * cfg["finetune_accum_steps"]
            pbar.set_postfix(
                loss = f"{running_loss / (step+1):.4f}",
                acc  = f"{100.*correct/total:.2f}%",
                lr   = f"{sched.get_last_lr()[0]:.2e}",
            )

        train_acc = 100.0 * correct / total
        print(f"  Epoch {epoch} | Train Acc = {train_acc:.2f}%")

        # Evaluation
        clf.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for batch in tqdm(test_ld, desc="  Eval", leave=False):
                ids    = batch["input_ids"].to(cfg["device"])
                mask   = batch["attention_mask"].to(cfg["device"])
                labels = batch["labels"].to(cfg["device"])
                with autocast():
                    logits = clf(ids, mask)
                correct += (logits.argmax(-1) == labels).sum().item()
                total   += labels.size(0)

        test_acc = 100.0 * correct / total
        marker   = "  <- best" if test_acc > best_test_acc else ""
        print(f"  Epoch {epoch} | Test  Acc = {test_acc:.2f}%{marker}\n")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(clf.state_dict(), cfg["finetune_save_path"])
            print(f"  Best model saved -> {cfg['finetune_save_path']}")

        if cfg["device"] == "cuda":
            torch.cuda.empty_cache()

    print(f"\n  Fine-tuning done | Best Test Accuracy = {best_test_acc:.2f}%")
    return clf


# ─────────────────────────────────────────────────────────────────────────────
# 12.  MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    pretrained_model = pretrain(CFG)

    if CFG["device"] == "cuda":
        torch.cuda.empty_cache()
        gc.collect()
        used = torch.cuda.memory_allocated() / 1e9
        print(f"\n  VRAM after pretraining cleanup: {used:.2f} GB")

    finetune(CFG, base_model=pretrained_model)

    print("\n" + "="*60)
    print("  ALL DONE!")
    print(f"  Pretrained weights : {CFG['pretrain_save_path']}")
    print(f"  Fine-tuned model   : {CFG['finetune_save_path']}")
    print("="*60 + "\n")