import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch

from src.decode import greedy_batch
from src.train import load_resume, run_training


def load_parallel_corpus(en_path, es_path):
    """Helper to load text files into lists."""
    with open(en_path, 'r', encoding='utf-8') as f:
        en_lines = [line.strip() for line in f]
    with open(es_path, 'r', encoding='utf-8') as f:
        es_lines = [line.strip() for line in f]
    return en_lines, es_lines


def main():
    """Original local run: data/data/processed + models/models/spm_shared.model, 90/10 split."""
    EN_FILE = os.path.join("data", "data", "processed", "all_en.txt")
    ES_FILE = os.path.join("data", "data", "processed", "all_es.txt")
    SPM_MODEL = os.path.join("models", "models", "spm_shared.model")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    if not os.path.exists(EN_FILE) or not os.path.exists(ES_FILE):
        raise FileNotFoundError(
            f"Missing data files: {EN_FILE} or {ES_FILE}. "
            "Please ensure your text data is in the 'data/data/processed/' folder."
        )

    full_en, full_es = load_parallel_corpus(EN_FILE, ES_FILE)

    # Shuffle and split data
    combined = list(zip(full_en, full_es))
    random.seed(42)
    random.shuffle(combined)
    full_en, full_es = zip(*combined)

    split_idx = int(len(full_en) * 0.9)
    train_en, val_en = list(full_en[:split_idx]), list(full_en[split_idx:])
    train_es, val_es = list(full_es[:split_idx]), list(full_es[split_idx:])

    print(f"Loaded {len(full_en)} pairs.")
    print(f"Training on {len(train_en)}, Validating on {len(val_en)}")

    # Training loop
    model, src_tok, tgt_tok = run_training(
        src_sentences_train=train_es,
        tgt_sentences_train=train_en,
        src_sentences_val=val_es,
        tgt_sentences_val=val_en,
        sp_model_path=SPM_MODEL,
        device=device
    )

    print("\nTraining complete.")


# ---------------------------------------------------------------------------
# Config-driven run (python main.py --config configs/retrain.yaml)
# ---------------------------------------------------------------------------

def build_pairs(cfg):
    """Read the raw Europarl files and clean them, as data/data/clean.py does, but with the
    number of lines and the length limit taken from the config (clean.py used 20,000 / 120)."""
    raw = cfg["raw_dir"]
    en_path = os.path.join(raw, "europarl-v7.es-en.en")
    es_path = os.path.join(raw, "europarl-v7.es-en.es")
    pairs = []
    with open(en_path, encoding="utf-8") as f_en, open(es_path, encoding="utf-8") as f_es:
        for i, (en, es) in enumerate(zip(f_en, f_es)):
            if i >= cfg["max_lines"]:
                break
            en, es = " ".join(en.split()), " ".join(es.split())
            if en and es and len(en) <= cfg["max_chars"] and len(es) <= cfg["max_chars"]:
                pairs.append((es, en))  # src=ES, tgt=EN
    return pairs


def train_tokenizer(cfg, train_pairs, out_dir):
    """Same settings as prepare_data.py, trained on this run's training split only."""
    import sentencepiece as spm

    corpus = os.path.join(out_dir, "spm_corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        for es, en in train_pairs:
            f.write(es + "\n" + en + "\n")
    prefix = os.path.join(out_dir, "spm_shared")
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=prefix, vocab_size=cfg["vocab_size"], model_type="bpe",
        character_coverage=1.0, input_sentence_size=1000000, shuffle_input_sentence=True,
        user_defined_symbols="<pad>,<s>,</s>",
    )
    os.remove(corpus)
    return prefix + ".model"


def load_config(path):
    """YAML when PyYAML is installed (Colab has it); JSON otherwise. The Helm writes JSON run
    configs for this project, so local runs need no extra package."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        return json.loads(text)


def build_mix_pairs(cfg):
    """A multi-domain mix (configs/mix-v1.yaml): the first max_pairs of each pool that
    build_mix.py wrote to <data_root>/pools/. Pools are pre-shuffled, so "first N" is a sample."""
    root, pairs, counts = cfg["data_root"], [], {}
    for d in cfg["datasets"]:
        with open(os.path.join(root, "pools", d["name"] + ".es"), encoding="utf-8") as f_es, \
             open(os.path.join(root, "pools", d["name"] + ".en"), encoding="utf-8") as f_en:
            chunk = [(es.rstrip("\n"), en.rstrip("\n")) for es, en, _ in zip(f_es, f_en, range(d["max_pairs"]))]
        pairs += chunk
        counts[d["name"]] = len(chunk)
    return pairs, counts


def load_eval_sets(root):
    """The fixed per-domain evaluation sets: {domain: (spanish lines, english lines)}."""
    sets = {}
    for es_file in sorted(Path(root, "eval").glob("*.es")):
        es = es_file.read_text(encoding="utf-8").splitlines()
        en = es_file.with_suffix(".en").read_text(encoding="utf-8").splitlines()
        sets[es_file.stem] = (es, en)
    return sets


def run_key(cfg, spm_path):
    """Changes if the config or the tokenizer does, so a run never resumes from another run's state."""
    tokenizer = hashlib.sha1(Path(spm_path).read_bytes()).hexdigest()
    return hashlib.sha1((json.dumps(cfg, sort_keys=True) + tokenizer).encode()).hexdigest()


def run_from_config(path):
    cfg = load_config(path)
    out_dir = cfg["output_dir"]
    model_dir = os.path.join(out_dir, "model")  # what Sea trials loads: checkpoint + tokenizer + test set
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    eval_sets = {}
    if cfg.get("datasets"):
        # Multi-domain mix: the test sets are the fixed per-domain eval sets, not cut from the data.
        pairs, counts = build_mix_pairs(cfg)
        eval_sets = load_eval_sets(cfg["data_root"])
        n_test = 0
        print("Mix:", ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    else:
        pairs = build_pairs(cfg)
        n_test = cfg["test_size"]
    random.seed(cfg["seed"])
    random.shuffle(pairs)
    n_val = int(len(pairs) * cfg["val_fraction"])
    test, val, train = pairs[:n_test], pairs[n_test:n_test + n_val], pairs[n_test + n_val:]
    print(f"{len(pairs)} pairs: train {len(train)}, val {len(val)}, test {len(test) or sum(len(v[0]) for v in eval_sets.values())}")
    if eval_sets:  # keep the eval sets with the model too, like test_es.txt for single-corpus runs
        os.makedirs(os.path.join(model_dir, "eval"), exist_ok=True)
        for name, (es, en) in eval_sets.items():
            Path(model_dir, "eval", name + ".es").write_text("\n".join(es) + "\n", encoding="utf-8")
            Path(model_dir, "eval", name + ".en").write_text("\n".join(en) + "\n", encoding="utf-8")


    # The test set is never trained on; it travels with the model so evaluations stay comparable.
    # (Mix runs are scored on the fixed eval sets instead, so they have no test file to write.)
    if test:
        with open(os.path.join(model_dir, "test_es.txt"), "w", encoding="utf-8") as f_es, \
             open(os.path.join(model_dir, "test_en.txt"), "w", encoding="utf-8") as f_en:
            for es, en in test:
                f_es.write(es + "\n")
                f_en.write(en + "\n")

    # direction: es-en (the default, and every run before mix-v3) or en-es. Everything above is
    # (Spanish, English); from here on pairs are (source, target). direction.txt travels with the
    # model so translate.py, eval.py and the Helm know which language to feed it.
    direction = cfg.get("direction", "es-en")
    if direction not in ("es-en", "en-es"):
        raise ValueError(f"direction must be es-en or en-es, not {direction!r}")
    Path(model_dir, "direction.txt").write_text(direction + "\n", encoding="utf-8")
    if direction == "en-es":
        train, val, test = ([(en, es) for es, en in part] for part in (train, val, test))
        eval_sets = {name: (en, es) for name, (es, en) in eval_sets.items()}
    print(f"Direction: {direction}")

    # After a disconnect, running this again carries on from the last finished epoch (see save_resume).
    # It has to keep the tokenizer it started with: SentencePiece samples its training text, so a
    # retrained one could number the word pieces differently, and the model would read nonsense.
    resume, resume_dir = None, os.path.join(out_dir, "resume")
    spm_path = os.path.join(model_dir, "spm_shared.model")
    if os.path.exists(spm_path):
        resume = load_resume(resume_dir, run_key(cfg, spm_path))
    if not resume:
        spm_path = train_tokenizer(cfg, train, model_dir) if cfg["retrain_tokenizer"] else cfg["tokenizer"]

    train_cfg = {k: cfg[k] for k in ("d_model", "nhead", "num_encoder_layers", "num_decoder_layers",
                                     "dim_feedforward", "dropout", "batch_size", "epochs", "warmup_steps",
                                     "label_smoothing", "bleu_every", "bleu_sentences", "lr_scale",
                                     "early_stop_patience", "norm_first", "spike_factor", "max_rollbacks",
                                     "report_every", "average_last") if k in cfg}
    train_cfg.update(save_dir=model_dir, resume_dir=resume_dir, run_key=run_key(cfg, spm_path))
    run_training(
        src_sentences_train=[src for src, _ in train], tgt_sentences_train=[tgt for _, tgt in train],
        src_sentences_val=[src for src, _ in val], tgt_sentences_val=[tgt for _, tgt in val],
        sp_model_path=spm_path, device=device, cfg=train_cfg, resume=resume,
    )

    # Final score: the *best* checkpoint (lowest validation loss) on the held-out test set.
    import sacrebleu
    from src.architecture import TransformerSeq2Seq
    from src.tokenizer import SPTokenizer
    from src.train import emit

    tok = SPTokenizer(os.path.join(model_dir, "spm_shared.model"))
    if not eval_sets:
        eval_sets = {"test": ([src for src, _ in test], [tgt for _, tgt in test])}
    # The best checkpoint is the run's result; an averaged one (average_last) is scored beside it as "_avg".
    for file, suffix in (("best_transformer.pt", ""), ("averaged_transformer.pt", "_avg")):
        if not os.path.exists(os.path.join(model_dir, file)):
            continue
        ckpt = torch.load(os.path.join(model_dir, file), map_location=device)
        model = TransformerSeq2Seq(tok.vocab_size(), tok.vocab_size(), dropout=0.0, pad_idx=tok.id_pad, **ckpt["arch"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        record, all_hyps, all_refs = {"step": ckpt["epoch"]}, [], []
        print(f"\n{'Averaged epochs ' + str(ckpt['averaged_epochs']) if suffix else 'Best epoch ' + str(ckpt['epoch'])}, greedy decoding:")
        for name, (srcs, refs) in eval_sets.items():
            hyps = greedy_batch(model, srcs, tok, device)
            bleu, chrf = sacrebleu.corpus_bleu(hyps, [refs]).score, sacrebleu.corpus_chrf(hyps, [refs]).score
            print(f"  {name:10} ({len(srcs)} sentences): BLEU {bleu:.2f}  chrF {chrf:.2f}")
            if len(eval_sets) > 1:
                record[f"test_bleu_{name}{suffix}"], record[f"test_chrf_{name}{suffix}"] = bleu, chrf
            all_hyps += hyps
            all_refs += refs
            for s, hyp, ref in list(zip(srcs, hyps, refs))[:2 if not suffix else 0]:
                print(f"    SRC {s}\n    OUT {hyp}\n    REF {ref}\n")
        record[f"test_bleu{suffix}"] = sacrebleu.corpus_bleu(all_hyps, [all_refs]).score
        record[f"test_chrf{suffix}"] = sacrebleu.corpus_chrf(all_hyps, [all_refs]).score
        print(f"  overall: BLEU {record[f'test_bleu{suffix}']:.2f}  chrF {record[f'test_chrf{suffix}']:.2f}")
        emit(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Spanish-English Transformer (either direction).")
    parser.add_argument("--config", help="YAML config (see configs/retrain.yaml); omit for the original run")
    args = parser.parse_args()
    if args.config:
        run_from_config(args.config)
    else:
        main()
