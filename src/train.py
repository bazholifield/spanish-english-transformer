import os, math, shutil, time
from collections import deque
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .architecture import TransformerSeq2Seq
from .tokenizer import SPTokenizer
from .dataset import Seq2SeqDataset, collate_fn
from .decode import greedy_batch

def teacher_forcing(tgt_batch):
    """Split encoded targets [<s>, w1 … wn, </s>] into decoder input [<s>, w1 … wn] and labels
    [w1 … wn, </s>]. (shift_right on the full target fed <s>, <s> and taught the model to predict
    <s> first, so it never started a sentence on its own.)"""
    return tgt_batch[:, :-1], tgt_batch[:, 1:]


def train_epoch(model, dataloader, optimizer, criterion, device, tgt_bos_id, scaler, scheduler=None,
                step0=0, report_every=0):
    """One pass over the data. With report_every, emits a stability record every N steps: the
    gradient size before clipping (mean and max over the window), how many steps fp16 overflowed
    and skipped, and the GradScaler's scale. A blow-up shows as grad_norm climbing; an fp16
    problem as overflow_steps rising and loss_scale collapsing."""
    model.train()
    total_loss = 0.0
    win_loss, win_norms, win_overflow = 0.0, [], 0
    for i, (src_batch, tgt_batch) in enumerate(dataloader, 1):
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)
        optimizer.zero_grad()

        decoder_input, labels = teacher_forcing(tgt_batch)

        with torch.cuda.amp.autocast():
            logits = model(src_batch, decoder_input)
            V = logits.size(-1)
            logits_flat = logits.reshape(-1, V)
            tgt_flat = labels.reshape(-1)
            loss = criterion(logits_flat, tgt_flat)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()  # size before clipping

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

        if report_every:
            win_loss += loss.item()
            if math.isfinite(grad_norm):
                win_norms.append(grad_norm)
            else:
                win_overflow += 1  # GradScaler skips this step and lowers its scale
            if i % report_every == 0:
                emit({"step": step0 + i, "loss": win_loss / report_every,
                      "grad_norm": sum(win_norms) / len(win_norms) if win_norms else float("nan"),
                      "grad_norm_max": max(win_norms, default=float("nan")),
                      "overflow_steps": win_overflow, "loss_scale": scaler.get_scale(),
                      "learning_rate": scheduler.get_last_lr()[0] if scheduler else None})
                win_loss, win_norms, win_overflow = 0.0, [], 0

    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device, tgt_bos_id):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src_batch, tgt_batch in dataloader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            decoder_input, labels = teacher_forcing(tgt_batch)
            logits = model(src_batch, decoder_input)
            V = logits.size(-1)
            logits_flat = logits.reshape(-1, V)
            tgt_flat = labels.reshape(-1)
            loss = criterion(logits_flat, tgt_flat)
            total_loss += loss.item()
    return total_loss / len(dataloader)

try:  # live curves when launched from the Helm (helm/training/launch.py); a no-op otherwise
    from helm_metrics import emit
except ImportError:
    def emit(record):
        pass


# Defaults reproduce the original hardcoded run; a config (configs/*.yaml) overrides any of them.
DEFAULTS = {
    "d_model": 512, "nhead": 8, "num_encoder_layers": 6, "num_decoder_layers": 6,
    "dim_feedforward": 2048, "dropout": 0.05, "batch_size": 64, "epochs": 40,
    "warmup_steps": 8000, "label_smoothing": 0.1, "bleu_every": 0, "bleu_sentences": 200,
    "lr_scale": 1.0,             # multiplies the whole Noam schedule (0.5 halves the peak)
    "early_stop_patience": 0,    # stop after N epochs without a new best val loss (0 = never)
    "norm_first": False,         # Pre-LayerNorm transformer (more stable; new runs only)
    "spike_factor": 0.0,         # val loss > best × this (or NaN) → roll back to the best checkpoint (0 = off)
    "max_rollbacks": 3,          # give up after this many rollbacks
    "report_every": 500,         # steps between stability records to the Helm (0 = off)
    "average_last": 0,           # also save the mean of the last N epochs' weights (0 = off; ~275 MB RAM each)
    "save_dir": os.path.join("models", "models"),
    "resume_dir": None,          # save the full training state here after every epoch (None = off)
    "run_key": None,             # identifies the config and tokenizer, so a run only resumes its own state
}


# ---- picking up after a disconnect ----------------------------------------------------------------
def save_resume(folder, state):
    """Keep everything the next epoch needs. Two files take turns (odd and even epochs): if the
    machine dies while one is being written, or before Drive has uploaded it, the other still holds
    the epoch before. A failed save is only a warning, since training itself is fine without it."""
    path = os.path.join(folder, f"resume_{'odd' if state['epoch'] % 2 else 'even'}.pt")
    try:
        os.makedirs(folder, exist_ok=True)
        torch.save(state, path)
    except (OSError, RuntimeError) as e:
        print(f" ! Couldn't save the resume state to {path}: {e}")


def load_resume(folder, run_key):
    """The newest readable state in folder that belongs to this run, or None to start from epoch 1."""
    files = sorted(Path(folder).glob("resume_*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    for path in files:
        try:
            state = torch.load(path, map_location="cpu")
        except Exception as e:  # cut off mid-write: whatever the error, the other file is the fallback
            print(f" ! {path.name} can't be read ({type(e).__name__}), trying the other one")
            continue
        if state["run_key"] == run_key:
            return state
        print(f" ! {path.name} belongs to a different config or tokenizer, so it's ignored")
    return None


def run_training(src_sentences_train, tgt_sentences_train,
                 src_sentences_val, tgt_sentences_val,
                 sp_model_path, device=None, cfg=None, resume=None):
    """resume: a state from load_resume, to carry on after its epoch instead of starting at 1."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    sp = SPTokenizer(sp_model_path)
    src_tok, tgt_tok = sp, sp
    pad_idx, bos_idx, eos_idx = src_tok.id_pad, tgt_tok.id_bos, tgt_tok.id_eos

    print("Special token IDs -- PAD:", pad_idx, "BOS:", bos_idx, "EOS:", eos_idx)
    print("Tokenizer vocab size -- SRC:", src_tok.vocab_size(), "TGT:", tgt_tok.vocab_size())

    train_ds = Seq2SeqDataset(src_sentences_train, tgt_sentences_train, src_tok, tgt_tok)
    val_ds   = Seq2SeqDataset(src_sentences_val, tgt_sentences_val, src_tok, tgt_tok)
    BATCH = cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  collate_fn=lambda b: collate_fn(b, pad_idx))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_idx))

    src_vocab_size = src_tok.vocab_size()
    tgt_vocab_size = tgt_tok.vocab_size()
    print("SRC vocab size:", src_vocab_size, "TGT vocab size:", tgt_vocab_size)

    arch = {k: cfg[k] for k in ("d_model", "nhead", "num_encoder_layers", "num_decoder_layers", "dim_feedforward",
                                "norm_first")}
    print("Initializing model on CPU first for safety...")
    model = TransformerSeq2Seq(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        dropout=cfg["dropout"], pad_idx=pad_idx, **arch
    )

    print("Moving model to device:", device)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=cfg["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    scaler = torch.cuda.amp.GradScaler()

    lr_mult = [1.0]  # halved on every rollback; a list so lr_lambda sees the change

    def lr_lambda(step):
        warmup = cfg["warmup_steps"]
        step = max(step, 1)
        noam = (1.0 / math.sqrt(cfg["d_model"])) * min(1.0 / math.sqrt(step), step * (warmup ** -1.5))
        return cfg["lr_scale"] * lr_mult[0] * noam

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    save_dir = cfg["save_dir"]
    save_path = os.path.join(save_dir, "best_transformer.pt")
    os.makedirs(save_dir, exist_ok=True)
    if os.path.abspath(sp_model_path) != os.path.abspath(os.path.join(save_dir, "spm_shared.model")):
        shutil.copy(sp_model_path, os.path.join(save_dir, "spm_shared.model"))  # keep model + tokenizer together

    N_EPOCHS = cfg["epochs"]
    steps_per_epoch = len(train_loader)
    best_val = float('inf')
    stale = 0  # epochs since the last new best
    rollbacks = 0
    recent = deque(maxlen=cfg["average_last"] or 1)  # CPU copies of the last epochs' weights
    first_epoch = 1

    def save_best(epoch):
        torch.save({
            'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict(),
            'epoch': epoch,
            'val_loss': best_val,
            # Everything inference needs to rebuild this model exactly:
            'special_ids': {'pad': pad_idx, 'bos': bos_idx, 'eos': eos_idx},
            'arch': arch,
            'decoder_input': 'standard',  # [<s>, w1 …] → [w1 …, </s>]; decode from [<s>]
        }, save_path)

    def save_progress(epoch, done=False):
        """done: training is over (early stop or divergence), so a rerun goes straight to scoring."""
        if cfg["resume_dir"]:
            save_resume(cfg["resume_dir"], {
                "run_key": cfg["run_key"], "epoch": epoch, "done": done,
                "model_state": model.state_dict(), "optim_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(), "lr_mult": lr_mult[0],
                "best_val": best_val, "stale": stale, "rollbacks": rollbacks, "recent": list(recent),
                # Shuffling and dropout carry on from the same random state, as if never interrupted.
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            })

    if resume:
        model.load_state_dict(resume["model_state"])
        optimizer.load_state_dict(resume["optim_state"])
        lr_mult[0] = resume["lr_mult"]
        scheduler.load_state_dict(resume["scheduler_state"])
        if resume["scaler_state"]:  # empty on a CPU, where fp16 is off
            scaler.load_state_dict(resume["scaler_state"])
        best_val, stale, rollbacks = resume["best_val"], resume["stale"], resume["rollbacks"]
        recent.extend(resume["recent"])
        done_epochs = resume["epoch"]
        first_epoch = N_EPOCHS + 1 if resume["done"] else done_epochs + 1
        if stale == 0:  # that epoch was the best so far, and its own checkpoint may not have reached Drive
            save_best(done_epochs)
        torch.set_rng_state(resume["rng"])
        if torch.cuda.is_available() and len(resume["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        print(f"Resuming: {done_epochs} of {N_EPOCHS} epochs already done (best val loss {best_val:.4f})"
              + ("; training had finished, so on to scoring." if first_epoch > N_EPOCHS else "."))
        emit({"event": "resume", "step": done_epochs * steps_per_epoch, "epoch": done_epochs})
        resume.clear()  # the model has its own copy now; this frees about 2 GB of RAM

    emit({"event": "start", "max_steps": N_EPOCHS * steps_per_epoch, "epochs": N_EPOCHS, "batch_size": BATCH,
          "device": str(device), "train_pairs": len(train_ds), "val_pairs": len(val_ds)})
    for epoch in range(first_epoch, N_EPOCHS + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, bos_idx, scaler, scheduler,
                                 step0=(epoch - 1) * steps_per_epoch, report_every=cfg["report_every"])
        val_loss = evaluate(model, val_loader, criterion, device, bos_idx)
        t1 = time.time()
        print(f"Epoch {epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} time={t1-t0:.1f}s")
        step = epoch * steps_per_epoch
        record = {"step": step, "epoch": epoch, "loss": train_loss, "eval_loss": val_loss,
                  "learning_rate": scheduler.get_last_lr()[0], "epoch_seconds": round(t1 - t0, 1)}

        if cfg["bleu_every"] and (epoch % cfg["bleu_every"] == 0 or epoch == N_EPOCHS):
            import sacrebleu
            n = cfg["bleu_sentences"]
            hyps = greedy_batch(model, list(src_sentences_val[:n]), tgt_tok, device)
            record["eval_bleu"] = sacrebleu.corpus_bleu(hyps, [list(tgt_sentences_val[:n])]).score
            print(f"  val BLEU ({n} sentences, greedy): {record['eval_bleu']:.2f}")
        emit(record)

        finite = math.isfinite(train_loss) and math.isfinite(val_loss)
        spiked = cfg["spike_factor"] and math.isfinite(best_val) and val_loss > best_val * cfg["spike_factor"]
        if not finite or spiked:
            # Diverged (fp16 overflow, a bad batch, too high a learning rate). The weights are damaged
            # and rarely recover on their own, so restore the best checkpoint (model + optimizer) and
            # continue at half the learning rate; after max_rollbacks, stop with the best model intact.
            if cfg["spike_factor"] and rollbacks < cfg["max_rollbacks"] and os.path.exists(save_path):
                rollbacks += 1
                best = torch.load(save_path, map_location=device)
                model.load_state_dict(best["model_state"])
                optimizer.load_state_dict(best["optim_state"])
                lr_mult[0] *= 0.5
                scaler = torch.cuda.amp.GradScaler()
                print(f" ! Val loss {val_loss:.4f} vs best {best_val:.4f} at epoch {epoch}: rolled back to epoch "
                      f"{best['epoch']}, learning rate ×{lr_mult[0]:g} (rollback {rollbacks}/{cfg['max_rollbacks']}).")
                emit({"event": "rollback", "step": step, "epoch": epoch, "to_epoch": best["epoch"], "lr_mult": lr_mult[0]})
                recent.clear()  # the weights just jumped back; don't average across the jump
                stale += 1  # a rolled-back epoch is an epoch without improvement
                if cfg["early_stop_patience"] and stale >= cfg["early_stop_patience"]:
                    print(f" > No improvement for {stale} epochs; stopping early (best val loss {best_val:.4f}).")
                    emit({"event": "early_stop", "step": step, "epoch": epoch})
                    save_progress(epoch, done=True)
                    break
                save_progress(epoch)
                continue
            print(f" ! Training diverged at epoch {epoch}; stopping. Best val loss was {best_val:.4f}.")
            emit({"event": "diverged", "step": step, "epoch": epoch})
            stale += 1  # these weights are damaged: a rerun mustn't take them for the best
            save_progress(epoch, done=True)
            break

        if cfg["average_last"]:
            recent.append((epoch, {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}))

        if val_loss < best_val:
            best_val = val_loss
            save_best(epoch)
            print(f" > New best model saved to {save_path} (Val Loss: {val_loss:.4f})")
            emit({"event": "checkpoint", "step": step, "best": save_path})
            stale = 0
        else:
            stale += 1
            if cfg["early_stop_patience"] and stale >= cfg["early_stop_patience"]:
                print(f" > No improvement for {stale} epochs; stopping early (best val loss {best_val:.4f}).")
                emit({"event": "early_stop", "step": step, "epoch": epoch})
                save_progress(epoch, done=True)
                break
        save_progress(epoch)

    if len(recent) >= 2:
        # Checkpoint averaging: the mean of the last few epochs' weights usually sits in a flatter,
        # better spot than any single epoch, for free. Saved beside the best checkpoint, not over it.
        epochs = [e for e, _ in recent]
        averaged = {k: (sum(sd[k].float() for _, sd in recent) / len(recent)).to(v.dtype) if v.is_floating_point() else v
                    for k, v in recent[-1][1].items()}
        model.load_state_dict(averaged)
        val_loss = evaluate(model, val_loader, criterion, device, bos_idx)
        avg_path = os.path.join(save_dir, "averaged_transformer.pt")
        torch.save({'model_state': averaged, 'epoch': epochs[-1], 'averaged_epochs': epochs, 'val_loss': val_loss,
                    'special_ids': {'pad': pad_idx, 'bos': bos_idx, 'eos': eos_idx}, 'arch': arch,
                    'decoder_input': 'standard'}, avg_path)
        print(f" > Averaged epochs {epochs[0]}-{epochs[-1]}: val loss {val_loss:.4f} (best single epoch {best_val:.4f}), "
              f"saved to {avg_path}")
        emit({"event": "averaged", "epochs": epochs, "eval_loss_averaged": val_loss, "file": avg_path})

    return model, src_tok, tgt_tok
