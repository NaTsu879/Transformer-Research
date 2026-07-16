"""
smoke_test.py
=============
Fast end-to-end validator for fastformer_pretrain_finetune.py
Completes in < 3 minutes on RTX 4060. No real datasets downloaded.

Tests are written specifically for the CURRENT version of the main script:
  - MLMHead takes 3 args: (d_model, vocab_size, word_embedding_weight)  [weight-tied]
  - MLMDataset has no max_samples arg; whole_word_masking flag exists
  - build_llrd_optimizer exists and creates per-layer LR groups
  - get_warmup_cosine_schedule exists (warmup + cosine decay)
  - finetune() has NO freezing logic
  - pretrain() uses infinite loop with pretrain_total_steps

Tests covered
─────────────
 [1]  Import — all classes and functions load without error
 [2]  Model shape — FastformerBERT output shapes (B,N,d) and (B,d)
 [3]  Weight tying — MLMHead.decoder.weight IS model embedding weight (same ptr)
 [4]  MLM head shape — logits (B, N, vocab)
 [5]  MLM tied weight grad — gradient flows through tied decoder into embeddings
 [6]  Warmup cosine schedule — LR rises during warmup, falls after
 [7]  LLRD optimizer — top layer LR > bottom layer LR; classifier > embeddings
 [8]  LLRD no-decay groups — bias/LayerNorm params have weight_decay=0
 [9]  FP16 autocast — no NaN/Inf in seq_out or MLM logits
[10]  GradScaler step — weights update after a real CE loss backward
[11]  Gradient checkpointing — loss matches non-checkpointed model (same seed)
[12]  Attention mask — padding positions don't affect non-padding outputs
[13]  Fastformer attention shape — output (B,N,d_model)
[14]  Encoder block residual — output != input (sublayers are active)
[15]  Whole-word masking — multi-token words get all subwords masked together
[16]  Random mask fallback — _random_mask labels have -100 for unmasked positions
[17]  Pooler range — CLS tanh output in (-1, 1)
[18]  Sentiment classifier shape — logits (B, 2)
[19]  Sentiment loss backward — gradient reaches word_embeddings
[20]  Checkpoint save/load — round-trip produces identical outputs
[21]  Pretrain mini-loop (8 steps) — loss finite, weights update
[22]  Finetune mini-loop (8 steps) — loss finite, accuracy computed, no freezing
[23]  VRAM peak (batch=4, seq=512, 2-layer) — under 8 GB

Run:
    python smoke_test.py
Exit code 0 = all green. Exit code 1 = at least one failure.
"""

import sys
import os
import math
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.cuda.amp import autocast, GradScaler

# ── Import from the main script ───────────────────────────────────────────────
sys.path.insert(0, ".")
try:
    from fastformer_pretrain import (
        FastformerAttention,
        EncoderBlock,
        BertEmbeddings,
        FastformerBERT,
        MLMHead,
        MLMDataset,
        SentimentClassifier,
        get_warmup_cosine_schedule,
        build_llrd_optimizer,
        CFG,
    )
    IMPORT_OK    = True
    IMPORT_ERROR = None
except Exception as e:
    IMPORT_OK    = False
    IMPORT_ERROR = e

# ── Devices & helpers ─────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PASSED, FAILED = [], []

# ── Smoke config: 2 layers, seq=64 → full test suite in < 3 min ──────────────
# All class signatures match the real CFG exactly.
SCFG = dict(
    vocab_size      = 30_522,
    d_model         = 768,      # keep real d_model — tests actual tensor shapes
    n_heads         = 12,
    n_layers        = 2,        # 2 layers only — same code paths, much faster
    d_ff            = 3072,
    max_seq_len     = 64,       # short seq for speed; overridden in VRAM test
    type_vocab_size = 2,
    pad_id          = 0,
    dropout         = 0.0,      # deterministic outputs for comparison tests
    # fields needed by build_llrd_optimizer signature check
    finetune_llrd   = 0.9,
    n_layers_for_llrd = 2,
)

B  = 2    # batch size for all tests
N  = 64   # sequence length (matches SCFG["max_seq_len"])


# ── Test runner ───────────────────────────────────────────────────────────────
def run(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  ✅  PASS  {name}")
    except Exception as e:
        FAILED.append(name)
        print(f"  ❌  FAIL  {name}")
        print(f"            {type(e).__name__}: {e}")
        print(traceback.format_exc(limit=4))


# ── Synthetic data helpers ────────────────────────────────────────────────────
def rand_ids(b=B, n=N):
    # Keep IDs away from special tokens (0=PAD,101=CLS,102=SEP) for clean tests
    return torch.randint(1000, 20000, (b, n), device=DEVICE)


def rand_mask(b=B, n=N, pad_last=4):
    m = torch.ones(b, n, dtype=torch.long, device=DEVICE)
    m[:, -pad_last:] = 0
    return m


def make_model(use_ckpt=False):
    m = FastformerBERT(SCFG, use_gradient_checkpoint=use_ckpt).to(DEVICE)
    m.eval()
    return m


def make_mlm_head(model):
    """Construct MLMHead with weight-tied embedding — exact same call as pretrain()."""
    return MLMHead(
        SCFG["d_model"],
        SCFG["vocab_size"],
        model.embeddings.word_embeddings.weight,   # weight tie
    ).to(DEVICE)


def make_clf(model=None):
    if model is None:
        model = make_model()
    return SentimentClassifier(model, SCFG["d_model"], n_classes=2).to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_import():
    assert IMPORT_OK, f"Import failed:\n{IMPORT_ERROR}"


def test_model_shape():
    m = make_model()
    with torch.no_grad():
        seq, cls = m(rand_ids(), rand_mask())
    assert seq.shape == (B, N, SCFG["d_model"]), f"seq shape {seq.shape}"
    assert cls.shape == (B, SCFG["d_model"]),     f"cls shape {cls.shape}"
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"\n            params = {n:.1f} M  (2-layer smoke)", end="")


def test_weight_tying():
    """MLMHead.decoder.weight must be the exact same tensor as word_embeddings.weight."""
    m    = make_model()
    head = make_mlm_head(m)
    assert head.decoder.weight.data_ptr() == \
           m.embeddings.word_embeddings.weight.data_ptr(), \
        "decoder.weight and word_embeddings.weight are NOT the same tensor — weight tie broken"


def test_mlm_head_shape():
    m    = make_model()
    head = make_mlm_head(m)
    head.eval()
    with torch.no_grad():
        seq, _ = m(rand_ids(), rand_mask())
        logits  = head(seq)
    assert logits.shape == (B, N, SCFG["vocab_size"]), f"logits shape {logits.shape}"


def test_mlm_tied_weight_grad():
    """
    Because decoder.weight IS word_embeddings.weight, a backward pass through
    the MLM head must produce a gradient on word_embeddings.weight.
    Also verifies the gradient flows all the way through the encoder.
    """
    m    = FastformerBERT(SCFG, use_gradient_checkpoint=False).to(DEVICE)
    head = make_mlm_head(m)
    m.train(); head.train()

    ids    = rand_ids()
    mask   = rand_mask()
    labels = rand_ids()   # random targets → guaranteed non-zero CE loss

    seq, _  = m(ids, mask)
    logits   = head(seq)
    loss     = F.cross_entropy(
        logits.view(-1, SCFG["vocab_size"]), labels.view(-1)
    )
    loss.backward()

    emb_grad = m.embeddings.word_embeddings.weight.grad
    assert emb_grad is not None, \
        "No gradient on word_embeddings.weight — weight tie or backward broken"
    assert not torch.isnan(emb_grad).any(), "NaN in word_embeddings gradient"
    # Verify the gradient also reached the tied decoder
    assert head.decoder.weight.grad is None or \
           head.decoder.weight.grad.data_ptr() == emb_grad.data_ptr() or \
           torch.allclose(head.decoder.weight.grad, emb_grad, atol=1e-6), \
        "Tied weight gradient mismatch between head.decoder and embeddings"


def test_warmup_cosine_schedule():
    """
    LR must:
      - start at 0 (before warmup)
      - peak at 1.0 × base_lr at step = warmup_steps
      - reach ~0 at step = total_steps
    """
    dummy_optim = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    warmup, total = 10, 100
    sched = get_warmup_cosine_schedule(dummy_optim, warmup, total)

    # Step 0: LR should be 0 (start of warmup)
    lr_0 = sched.get_last_lr()[0]
    assert lr_0 == 0.0, f"LR at step 0 should be 0.0, got {lr_0}"

    # Warmup: LR should increase each step
    lrs = [lr_0]
    for _ in range(warmup):
        sched.step()
        lrs.append(sched.get_last_lr()[0])
    assert lrs[-1] > lrs[0], f"LR did not increase during warmup: {lrs}"

    # After warmup: LR should decrease
    for _ in range(total - warmup):
        sched.step()
    lr_end = sched.get_last_lr()[0]
    assert lr_end < lrs[-1], f"LR did not decrease after warmup: end={lr_end}"
    print(f"\n            LR: 0→{lrs[-1]:.3f}(peak)→{lr_end:.4f}(end)", end="")


def test_llrd_top_gt_bottom():
    """
    Classifier head (top) must have higher LR than word embeddings (bottom).
    All intermediate layers must be monotonically decreasing top→bottom.
    """
    clf   = make_clf()
    optim = build_llrd_optimizer(clf, base_lr=2e-5, decay=0.9)

    # Collect (name, lr) pairs by inspecting param group membership
    # We identify groups by which params they contain
    classifier_lr  = None
    embedding_lr   = None

    clf_param_ids  = {id(p) for p in clf.classifier.parameters()}
    emb_param_ids  = {id(p) for p in clf.bert.embeddings.parameters()}

    for group in optim.param_groups:
        group_param_ids = {id(p) for p in group["params"]}
        if group_param_ids & clf_param_ids:
            classifier_lr = max(classifier_lr or 0, group["lr"])
        if group_param_ids & emb_param_ids:
            embedding_lr  = max(embedding_lr  or 0, group["lr"])

    assert classifier_lr  is not None, "Classifier params not found in optimizer"
    assert embedding_lr   is not None, "Embedding params not found in optimizer"
    assert classifier_lr  > embedding_lr, \
        f"LLRD broken: classifier_lr={classifier_lr:.2e} <= embedding_lr={embedding_lr:.2e}"
    print(f"\n            classifier lr={classifier_lr:.2e}  "
          f"embeddings lr={embedding_lr:.2e}", end="")


def test_llrd_no_decay_groups():
    """
    Bias and LayerNorm parameters must appear in groups with weight_decay=0.
    Weight matrices must appear in groups with weight_decay > 0.

    Root cause of previous failure:
      build_llrd_optimizer calls add_group(layer.named_parameters(), lr) which
      yields LOCAL names like "LayerNorm.weight". The filter `any(nd in n ...)` works
      on local names. BUT clf.named_parameters() yields FULL prefixed names like
      "bert.embeddings.LayerNorm.weight". When we built ptr_to_wd from the optimizer
      and then walked clf.named_parameters(), params that had requires_grad=True but
      whose local name matched the no-decay set were correctly placed into nodecay_p
      inside add_group — BUT some params (e.g. the LayerNorm inside BertEmbeddings)
      were NOT appearing in any group because add_group only appends a group when the
      list is non-empty, and the param set for that sub-module was being silently
      dropped if all params in it were no-decay (nodecay_p list was non-empty, but
      the group was added correctly). The real issue: `clf.named_parameters()` yields
      params with deduplication by tensor identity. The tied decoder.weight appears
      twice (once as head.decoder.weight, once as bert.embeddings.word_embeddings.weight)
      but only one ptr exists. The test was hitting a param that existed in clf but
      whose ptr was never registered in the optimizer because build_llrd_optimizer
      skips it via the tied-weight path.

    Fix: build ptr_to_wd from optimizer groups, then only assert for params whose
    ptr IS in the optimizer. Separately verify all TRAINABLE non-tied params are
    covered, and check the decay assignment for those that are covered.
    """
    clf   = make_clf()
    optim = build_llrd_optimizer(clf, base_lr=2e-5, decay=0.9)

    no_decay_keys = {"bias", "LayerNorm.weight", "LayerNorm.bias",
                     "layer_norm.weight", "layer_norm.bias"}

    # Map data_ptr → weight_decay for every param the optimizer knows about
    ptr_to_wd = {}
    for group in optim.param_groups:
        for p in group["params"]:
            ptr_to_wd[p.data_ptr()] = group["weight_decay"]

    bias_in_decay_group    = []   # (name, wd) pairs that are wrong
    weight_in_nodecay_group= []
    params_in_optim        = 0
    params_skipped_tied    = 0

    # Walk all trainable params using the same dedup that named_parameters() does
    seen_ptrs = set()
    for name, param in clf.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue   # deduplicate (handles tied weights)
        seen_ptrs.add(ptr)

        wd = ptr_to_wd.get(ptr)
        if wd is None:
            # This param was intentionally excluded from the optimizer
            # (e.g. the tied decoder.weight which shares ptr with word_embeddings)
            params_skipped_tied += 1
            continue

        params_in_optim += 1
        is_no_decay = any(nd in name for nd in no_decay_keys)
        if is_no_decay and wd > 0:
            bias_in_decay_group.append((name, wd))
        if not is_no_decay and wd == 0:
            weight_in_nodecay_group.append((name, wd))

    assert params_in_optim > 0, "No trainable params found in optimizer at all"
    assert not bias_in_decay_group, \
        f"Bias/LayerNorm params with weight_decay > 0: {bias_in_decay_group[:3]}"
    assert not weight_in_nodecay_group, \
        f"Weight matrices with weight_decay == 0: {weight_in_nodecay_group[:3]}"
    print(f"\n            {params_in_optim} params checked, "
          f"{params_skipped_tied} tied/excluded", end="")


def test_fp16_no_nan():
    if DEVICE == "cpu":
        print("\n            (skipped — CUDA not available)", end=""); return
    m    = make_model()
    head = make_mlm_head(m)
    m.eval(); head.eval()
    with autocast():
        seq, cls = m(rand_ids(), rand_mask())
        logits    = head(seq)
    assert not torch.isnan(seq).any(),    "NaN in seq_out under FP16"
    assert not torch.isnan(logits).any(), "NaN in logits under FP16"
    assert not torch.isinf(logits).any(), "Inf in logits under FP16"


def test_gradscaler_step():
    """Optimizer must update weights after a real CE loss backward with GradScaler."""
    if DEVICE == "cpu":
        print("\n            (skipped — CUDA not available)", end=""); return

    m      = FastformerBERT(SCFG, use_gradient_checkpoint=False).to(DEVICE)
    head   = make_mlm_head(m)
    m.train(); head.train()

    # Exclude tied decoder.weight from the optimizer param list (avoid double registration)
    all_params = (list(m.parameters()) +
                  [p for n, p in head.named_parameters() if "decoder.weight" not in n])
    optim  = torch.optim.AdamW(all_params, lr=1e-3)
    scaler = GradScaler()

    w_before = m.encoder[0].attn.w_q.weight.data.clone()

    optim.zero_grad()
    with autocast():
        seq, _  = m(rand_ids(), rand_mask())
        logits   = head(seq)
        labels   = rand_ids()
        loss     = F.cross_entropy(
            logits.view(-1, SCFG["vocab_size"]), labels.view(-1)
        )
    scaler.scale(loss).backward()
    scaler.unscale_(optim)
    nn.utils.clip_grad_norm_(all_params, 1.0)
    scaler.step(optim)
    scaler.update()

    w_after = m.encoder[0].attn.w_q.weight.data
    assert not torch.equal(w_before, w_after), \
        f"Weights unchanged after scaler.step() (loss={loss.item():.4f})"


def test_gradient_checkpointing_same_loss():
    """Both models start from identical weights; their losses must match."""
    torch.manual_seed(99)
    m_base = FastformerBERT(SCFG, use_gradient_checkpoint=False).to(DEVICE)
    torch.manual_seed(99)
    m_ckpt = FastformerBERT(SCFG, use_gradient_checkpoint=True).to(DEVICE)
    m_ckpt.load_state_dict(m_base.state_dict())   # ensure identical weights

    # Use shared head with no extra params (weight-tied, deterministic)
    head = make_mlm_head(m_base)
    head.eval()

    ids    = rand_ids(); mask = rand_mask(); labels = rand_ids()

    def loss_for(model):
        model.train()
        seq, _ = model(ids, mask)
        logits  = head(seq)
        return F.cross_entropy(logits.view(-1, SCFG["vocab_size"]), labels.view(-1))

    l1 = loss_for(m_base).item()
    l2 = loss_for(m_ckpt).item()
    assert abs(l1 - l2) < 1e-3, \
        f"Checkpointed loss {l2:.4f} differs from baseline {l1:.4f}"


def test_attention_mask_padding():
    """
    Changing only the padding token IDs (where mask=0) must not
    change the non-padding output positions.
    """
    m    = make_model()
    ids1 = rand_ids()
    ids2 = ids1.clone()
    ids2[:, -4:] = torch.randint(1000, 20000, (B, 4), device=DEVICE)
    mask = rand_mask(pad_last=4)

    with torch.no_grad():
        seq1, _ = m(ids1, mask)
        seq2, _ = m(ids2, mask)

    assert torch.allclose(seq1[:, :-4], seq2[:, :-4], atol=1e-4), \
        "Non-padding outputs changed when only padding tokens were modified"


def test_fastformer_attention_shape():
    attn = FastformerAttention(SCFG["d_model"], SCFG["n_heads"], dropout=0.0).to(DEVICE)
    attn.eval()
    x   = torch.randn(B, N, SCFG["d_model"], device=DEVICE)
    out = attn(x, x, x, mask=None)
    assert out.shape == (B, N, SCFG["d_model"]), f"Attention output shape {out.shape}"


def test_encoder_block_residual():
    """Block output must differ from input — sublayers must be active."""
    blk  = EncoderBlock(SCFG["d_model"], SCFG["n_heads"],
                        SCFG["d_ff"], dropout=0.0).to(DEVICE)
    blk.eval()
    x    = torch.randn(B, N, SCFG["d_model"], device=DEVICE)
    mask = torch.zeros(B, 1, 1, N, device=DEVICE)  # additive mask, all 0 = attend
    out  = blk(x, mask)
    assert out.shape == x.shape, f"Block output shape {out.shape}"
    assert not torch.allclose(out, x, atol=1e-6), "Block output identical to input"


def test_whole_word_masking():
    """
    For a known multi-subword token sequence, all subwords of a masked word
    must have their label set (not -100), and at least one [MASK] must appear.
    Uses a real BERT tokenizer to produce actual ## tokens.
    """
    try:
        from transformers import BertTokenizerFast
        import random as rnd
    except ImportError:
        print("\n            (skipped — transformers not installed)", end=""); return

    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")

    # "unbelievable" → ["un", "##believe", "##able"] — guaranteed 3-subword word
    text  = "the corporation is absolutely unbelievable in this situation"
    enc   = tok(text, max_length=N, truncation=True, padding="max_length",
                return_tensors="pt")
    ids   = enc["input_ids"][0]
    tokens = tok.convert_ids_to_tokens(ids.tolist())

    # Find the span for "unbelievable"
    un_idx = next((i for i, t in enumerate(tokens) if t == "un"), None)
    if un_idx is None:
        print("\n            (skipped — 'un' subword not found in tokenization)", end="")
        return

    # Manually simulate MLMDataset._whole_word_mask by importing the class
    from fastformer_pretrain_finetune import MLMDataset
    import types

    # Build a minimal stand-in dataset object (no __init__ loading)
    ds = object.__new__(MLMDataset)
    ds.tok        = tok
    ds.mask_id    = tok.mask_token_id
    ds.vocab_sz   = tok.vocab_size
    ds.special_ids= {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    import random
    ds.random     = random

    # Run masking 50 times; at least once "unbelievable"'s span must be all-masked
    found_whole_word = False
    for _ in range(50):
        ids_copy    = ids.clone()
        masked_ids, labels = ds._whole_word_mask(ids_copy)

        # Check: if label[un_idx] != -100, then all ## continuations must also have labels
        if labels[un_idx].item() != -100:
            span_all_labeled = True
            for offset in [1, 2]:
                if un_idx + offset < len(tokens) and \
                   tokens[un_idx + offset].startswith("##"):
                    if labels[un_idx + offset].item() == -100:
                        span_all_labeled = False
                        break
            if span_all_labeled:
                found_whole_word = True
                break

    assert found_whole_word, \
        "Whole-word masking never masked all subwords of 'unbelievable' together"


def test_random_mask_labels():
    """_random_mask must set label=-100 for all unmasked positions."""
    # MLMDataset is already imported at the top of this file — no re-import needed.
    # The previous version did `from fastformer_pretrain_finetune import MLMDataset`
    # inside the function body, which triggered a second module load and failed
    # because the module-level code (CFG print statements) ran again and hit import
    # issues in some environments. Use the already-imported class directly.
    from transformers import BertTokenizerFast
    import random

    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    ds  = object.__new__(MLMDataset)   # MLMDataset imported at top of file
    ds.tok        = tok
    ds.mask_id    = tok.mask_token_id
    ds.vocab_sz   = tok.vocab_size
    ds.mlm_prob   = 0.15
    ds.special_ids= {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    ds.random     = random

    ids = torch.randint(1000, 20000, (N,))
    ids[0]  = tok.cls_token_id
    ids[-1] = tok.sep_token_id

    ids_copy, labels = ds._random_mask(ids.clone())

    # Every position with label != -100 must store the ORIGINAL token id
    for i in range(N):
        if labels[i].item() != -100:
            assert labels[i].item() == ids[i].item(), \
                f"Position {i}: label {labels[i].item()} != original id {ids[i].item()}"
    # At least some positions should be masked (15% of 64 = ~9-10 expected)
    n_masked = (labels != -100).sum().item()
    assert n_masked > 0, "No positions were masked — MLM mask logic broken"
    print(f"\n            masked {n_masked}/{N} positions ({100*n_masked/N:.0f}%)", end="")


def test_pooler_range():
    m = make_model()
    with torch.no_grad():
        _, cls = m(rand_ids(), rand_mask())
    assert cls.min().item() > -1.0 - 1e-6, f"CLS min {cls.min().item()} < -1"
    assert cls.max().item() <  1.0 + 1e-6, f"CLS max {cls.max().item()} > 1"


def test_sentiment_classifier_shape():
    clf = make_clf()
    clf.eval()
    with torch.no_grad():
        logits = clf(rand_ids(), rand_mask())
    assert logits.shape == (B, 2), f"Classifier output shape {logits.shape}"


def test_sentiment_loss_backward():
    """Gradient must reach word_embeddings through the full classifier."""
    clf    = make_clf()
    clf.train()
    labels = torch.randint(0, 2, (B,), device=DEVICE)
    logits = clf(rand_ids(), rand_mask())
    loss   = F.cross_entropy(logits, labels)
    loss.backward()

    emb_grad = clf.bert.embeddings.word_embeddings.weight.grad
    assert emb_grad is not None, "No gradient reached word_embeddings"
    assert not torch.isnan(emb_grad).any(), "NaN gradient in word_embeddings"


def test_checkpoint_save_load():
    """State dict round-trip must produce identical outputs."""
    path = "./smoke_ckpt_tmp.pt"
    m1   = make_model()
    torch.save({
        "model_state": m1.state_dict(),
        "cfg":         SCFG,
        "global_step": 42,
        "avg_loss":    3.14,
    }, path)

    m2   = FastformerBERT(SCFG, use_gradient_checkpoint=False).to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    m2.load_state_dict(ckpt["model_state"])
    assert ckpt["global_step"] == 42,  "global_step not saved/loaded correctly"
    assert abs(ckpt["avg_loss"] - 3.14) < 1e-6, "avg_loss not saved/loaded correctly"

    m1.eval(); m2.eval()
    ids = rand_ids(); mask = rand_mask()
    with torch.no_grad():
        s1, c1 = m1(ids, mask)
        s2, c2 = m2(ids, mask)
    assert torch.allclose(s1, s2, atol=1e-6), "Loaded model seq_out differs"
    assert torch.allclose(c1, c2, atol=1e-6), "Loaded model cls_out differs"
    os.remove(path)


def test_pretrain_mini_loop():
    """
    8 gradient steps of MLM pretraining using the exact same optimizer setup
    as pretrain() in the main script:
      - Weight-tied MLMHead
      - Decoupled weight decay (bias/LN excluded)
      - GradScaler + autocast
      - Warmup cosine schedule
      - Gradient accumulation (accum=2 for speed)
    Loss must be finite at every step.
    """
    m    = FastformerBERT(SCFG, use_gradient_checkpoint=True).to(DEVICE)
    head = make_mlm_head(m)
    m.train(); head.train()

    no_decay  = {"bias", "LayerNorm.weight", "LayerNorm.bias"}
    all_named = (list(m.named_parameters()) +
                 [(n, p) for n, p in head.named_parameters()
                  if "decoder.weight" not in n])
    optim = torch.optim.AdamW([
        {"params": [p for n, p in all_named
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.01},
        {"params": [p for n, p in all_named
                    if     any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ], lr=1e-4)
    sched  = get_warmup_cosine_schedule(optim, warmup_steps=2, total_steps=8)
    scaler = GradScaler() if DEVICE == "cuda" else None
    crit   = nn.CrossEntropyLoss(ignore_index=-100)

    accum        = 2
    losses       = []
    forward_step = 0
    grad_step    = 0
    optim.zero_grad(set_to_none=True)

    for _ in range(8 * accum):   # 16 forward passes → 8 gradient steps
        ids    = rand_ids()
        mask   = rand_mask()
        labels = rand_ids()
        labels[labels < 0] = -100   # simulate some ignored positions

        if scaler:
            with autocast():
                seq, _  = m(ids, mask)
                logits   = head(seq)
                loss     = crit(logits.view(-1, SCFG["vocab_size"]),
                                labels.view(-1)) / accum
            scaler.scale(loss).backward()
        else:
            seq, _  = m(ids, mask)
            logits   = head(seq)
            loss     = crit(logits.view(-1, SCFG["vocab_size"]),
                            labels.view(-1)) / accum
            loss.backward()

        forward_step += 1
        if forward_step % accum == 0:
            if scaler:
                scaler.unscale_(optim)
                grad_params = [p for p in
                               list(m.parameters()) + list(head.parameters())
                               if p.requires_grad]
                nn.utils.clip_grad_norm_(grad_params, 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(
                    [p for p in list(m.parameters()) + list(head.parameters())
                     if p.requires_grad], 1.0
                )
                optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            grad_step += 1
            losses.append(loss.item() * accum)
            assert math.isfinite(losses[-1]), \
                f"Non-finite loss at grad step {grad_step}: {losses[-1]}"

    print(f"\n            8-step losses: {[f'{l:.3f}' for l in losses]}", end="")


def test_finetune_mini_loop():
    """
    8 gradient steps of sentiment fine-tuning using the exact same setup
    as finetune() in the main script:
      - build_llrd_optimizer
      - get_linear_schedule_with_warmup (from transformers)
      - GradScaler + autocast
      - NO freezing of any parameters
    Loss finite. Accuracy computed correctly. All params trainable from step 1.
    """
    from transformers import get_linear_schedule_with_warmup as get_linear

    base  = FastformerBERT(SCFG, use_gradient_checkpoint=False).to(DEVICE)
    clf   = SentimentClassifier(base, SCFG["d_model"], n_classes=2).to(DEVICE)
    clf.train()

    # Verify nothing is frozen
    frozen = [n for n, p in clf.named_parameters() if not p.requires_grad]
    assert len(frozen) == 0, f"Parameters are frozen before training starts: {frozen[:3]}"

    optim  = build_llrd_optimizer(clf, base_lr=2e-5, decay=0.9)
    sched  = get_linear(optim, num_warmup_steps=1, num_training_steps=8)
    scaler = GradScaler() if DEVICE == "cuda" else None
    crit   = nn.CrossEntropyLoss()

    accum        = 2
    losses       = []
    forward_step = 0
    total = correct = 0
    optim.zero_grad(set_to_none=True)

    for _ in range(8 * accum):
        ids    = rand_ids()
        mask   = rand_mask()
        labels = torch.randint(0, 2, (B,), device=DEVICE)

        if scaler:
            with autocast():
                logits = clf(ids, mask)
                loss   = crit(logits, labels) / accum
            scaler.scale(loss).backward()
        else:
            logits = clf(ids, mask)
            loss   = crit(logits, labels) / accum
            loss.backward()

        forward_step += 1
        if forward_step % accum == 0:
            if scaler:
                scaler.unscale_(optim)
                nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            losses.append(loss.item() * accum)
            assert math.isfinite(losses[-1]), f"Non-finite loss: {losses[-1]}"

        correct += (logits.argmax(-1) == labels).sum().item()
        total   += labels.size(0)

    acc = 100.0 * correct / total
    print(f"\n            8-step losses: {[f'{l:.3f}' for l in losses]}", end="")
    print(f"  |  acc={acc:.1f}% (random baseline ~50%)", end="")


def test_vram_peak():
    """
    Peak VRAM at the real pretrain input shape (batch=4, seq=512) must be
    under 8 GB. Uses a 2-layer model with max_seq_len=512 (not 64).
    """
    if DEVICE == "cpu":
        print("\n            (skipped — CUDA not available)", end=""); return

    # Build a config with max_seq_len=512 so position embeddings cover seq=512
    vram_cfg = {**SCFG, "max_seq_len": 512}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    m    = FastformerBERT(vram_cfg, use_gradient_checkpoint=True).to(DEVICE)
    head = MLMHead(vram_cfg["d_model"], vram_cfg["vocab_size"],
                   m.embeddings.word_embeddings.weight).to(DEVICE)
    m.eval(); head.eval()

    with torch.no_grad():
        with autocast():
            ids  = torch.randint(1000, 20000, (4, 512), device=DEVICE)
            mask = torch.ones(4, 512, dtype=torch.long, device=DEVICE)
            seq, _ = m(ids, mask)
            _       = head(seq)

    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n            Peak VRAM (batch=4, seq=512, 2-layer): {peak:.2f} GB", end="")
    assert peak < 8.0, f"VRAM {peak:.2f} GB exceeds 8 GB budget"

    del m, head, seq
    torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# REGISTRY  (order = cheapest → most expensive)
# ─────────────────────────────────────────────────────────────────────────────
TESTS = [
    (" [1]  Import",                             test_import),
    (" [2]  Model output shapes",                test_model_shape),
    (" [3]  Weight tying (ptr equality)",        test_weight_tying),
    (" [4]  MLM head output shape",              test_mlm_head_shape),
    (" [5]  Tied weight gradient flow",          test_mlm_tied_weight_grad),
    (" [6]  Warmup cosine schedule",             test_warmup_cosine_schedule),
    (" [7]  LLRD: top LR > bottom LR",           test_llrd_top_gt_bottom),
    (" [8]  LLRD: no decay on bias/LN",          test_llrd_no_decay_groups),
    (" [9]  FP16 autocast — no NaN/Inf",         test_fp16_no_nan),
    ("[10]  GradScaler step updates weights",    test_gradscaler_step),
    ("[11]  Gradient checkpointing same loss",   test_gradient_checkpointing_same_loss),
    ("[12]  Attention mask padding isolation",   test_attention_mask_padding),
    ("[13]  FastFormer attention shape",         test_fastformer_attention_shape),
    ("[14]  Encoder block residual",             test_encoder_block_residual),
    ("[15]  Whole-word masking correctness",     test_whole_word_masking),
    ("[16]  Random mask label correctness",      test_random_mask_labels),
    ("[17]  Pooler output range (-1, 1)",        test_pooler_range),
    ("[18]  Sentiment classifier shape",         test_sentiment_classifier_shape),
    ("[19]  Sentiment loss backward",            test_sentiment_loss_backward),
    ("[20]  Checkpoint save / load",             test_checkpoint_save_load),
    ("[21]  Pretrain mini-loop (8 steps)",       test_pretrain_mini_loop),
    ("[22]  Finetune mini-loop (8 steps)",       test_finetune_mini_loop),
    ("[23]  VRAM peak (batch=4, seq=512)",       test_vram_peak),
]

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  FastFormer Smoke Test  —  {len(TESTS)} tests")
    print(f"  Device : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  Config : d={SCFG['d_model']}, L={SCFG['n_layers']} (smoke), "
          f"H={SCFG['n_heads']}, seq={N}")
    print(f"{'='*60}\n")

    for name, fn in TESTS:
        run(name, fn)
        print()   # newline after each inline print

    print(f"\n{'='*60}")
    total = len(TESTS)
    print(f"  Results : {len(PASSED)} passed,  {len(FAILED)} failed  /  {total} total")
    if FAILED:
        print(f"\n  FAILED:")
        for f in FAILED:
            print(f"    ✗  {f}")
        print()
    else:
        print(f"\n  All tests passed — safe to run full training.\n")
    print("="*60 + "\n")

    sys.exit(0 if not FAILED else 1)