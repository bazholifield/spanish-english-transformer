"""Picking a run up after a disconnect (save_resume and load_resume in src/train.py). The main check
is strict: a run that is cut off and started again must end with exactly the weights of a run that
was never interrupted. Tiny model and made-up sentences, so it needs no data and no GPU."""
import itertools
import json
import os

import pytest
import torch

import main
from src import train

EPOCHS = 5
torch.set_num_threads(1)  # with a model this small, several threads only get in each other's way


@pytest.fixture
def config(tmp_path):
    """A small mix in mix-v3's layout, and a function that writes a run config for it."""
    people = [("mi hermana", "my sister"), ("el gato", "the cat"), ("Tomás", "Tom"), ("la abuela", "the grandmother")]
    verbs = [("come", "eats"), ("ve", "sees"), ("quiere", "wants"), ("compra", "buys")]
    things = [("el pan", "the bread"), ("una casa", "a house"), ("dos libros", "two books"), ("la mesa", "the table")]
    pairs = [(f"{a} {b} {c}.", f"{x} {y} {z}.") for (a, x), (b, y), (c, z) in itertools.product(people, verbs, things)]
    for folder, part in (("pools", pairs), ("eval", pairs[:6])):
        (tmp_path / "mix" / folder).mkdir(parents=True)
        (tmp_path / "mix" / folder / "toy.es").write_text("\n".join(es for es, _ in part) + "\n", encoding="utf-8")
        (tmp_path / "mix" / folder / "toy.en").write_text("\n".join(en for _, en in part) + "\n", encoding="utf-8")

    def write(name, **changes):
        cfg = {"data_root": str(tmp_path / "mix"), "datasets": [{"name": "toy", "max_pairs": 100}], "val_fraction": 0.2,
               "seed": 1, "retrain_tokenizer": True, "vocab_size": 70, "d_model": 16, "nhead": 2, "num_encoder_layers": 1,
               "num_decoder_layers": 1, "dim_feedforward": 32, "dropout": 0.1, "epochs": EPOCHS, "batch_size": 8,
               "warmup_steps": 20, "norm_first": True, "average_last": 3, "output_dir": str(tmp_path / name), **changes}
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg))
        return str(path), tmp_path / name
    return write


class Disconnected(Exception):
    pass


def run(path, seed, monkeypatch, cut_in_epoch=None):
    """Run a config and return the epochs it trained; cut_in_epoch stops it in the middle of that one."""
    trained, real = [], train.train_epoch

    def counting(*args, **kwargs):
        loss = real(*args, **kwargs)
        if len(trained) + 1 == cut_in_epoch:
            raise Disconnected  # this epoch's work is lost, as it is when Colab drops
        trained.append(kwargs["step0"])
        return loss

    with monkeypatch.context() as m:
        m.setattr(train, "train_epoch", counting)
        torch.manual_seed(seed)
        if cut_in_epoch:
            with pytest.raises(Disconnected):
                main.run_from_config(path)
        else:
            main.run_from_config(path)
    return len(trained)


def assert_same_models(a, b):
    for name in ("best_transformer.pt", "averaged_transformer.pt"):
        x, y = (torch.load(d / "model" / name, map_location="cpu") for d in (a, b))
        assert x["epoch"] == y["epoch"] and x["val_loss"] == y["val_loss"]
        assert all(torch.equal(x["model_state"][k], y["model_state"][k]) for k in x["model_state"]), name


def test_a_run_cut_off_twice_ends_the_same_as_one_never_interrupted(config, monkeypatch):
    whole, whole_dir = config("whole")
    assert run(whole, 0, monkeypatch) == EPOCHS
    cut, cut_dir = config("cut")
    assert run(cut, 0, monkeypatch, cut_in_epoch=3) == 2
    # A new machine starts with a different random state; the saved one has to win.
    assert run(cut, 99, monkeypatch, cut_in_epoch=2) == 1    # trains epoch 3, cut off in epoch 4
    assert run(cut, 7, monkeypatch) == 2                     # epochs 4 and 5
    assert_same_models(whole_dir, cut_dir)


def test_a_half_written_file_falls_back_to_the_epoch_before(config, monkeypatch, capsys):
    whole, whole_dir = config("whole")
    run(whole, 0, monkeypatch)
    cut, cut_dir = config("cut")
    run(cut, 0, monkeypatch, cut_in_epoch=5)                 # epochs 1 to 4 are saved
    newest = cut_dir / "resume" / "resume_even.pt"
    newest.write_bytes(newest.read_bytes()[:5000])
    os.utime(newest)
    assert run(cut, 99, monkeypatch) == 2                    # back to epoch 3, so 4 and 5 again
    assert "can't be read" in capsys.readouterr().out
    assert_same_models(whole_dir, cut_dir)


def test_running_a_finished_run_again_only_scores_it(config, monkeypatch):
    path, out = config("done")
    run(path, 0, monkeypatch)
    before = torch.load(out / "model" / "best_transformer.pt", map_location="cpu")["model_state"]
    assert run(path, 99, monkeypatch) == 0
    after = torch.load(out / "model" / "best_transformer.pt", map_location="cpu")["model_state"]
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_a_changed_config_starts_from_the_beginning(config, monkeypatch):
    path, _ = config("run")
    run(path, 0, monkeypatch, cut_in_epoch=4)
    path, _ = config("run", dropout=0.2)
    assert run(path, 0, monkeypatch) == EPOCHS


def test_early_stopping_survives_a_disconnect(config, monkeypatch):
    """The epochs-without-improvement count is part of the saved state, and a run that had stopped
    early isn't trained any further."""
    values = iter([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    monkeypatch.setattr(train, "evaluate", lambda *a, **k: next(values))
    path, _ = config("patience", early_stop_patience=2, average_last=0)
    assert run(path, 0, monkeypatch, cut_in_epoch=3) == 2    # best, then one epoch without improvement
    assert run(path, 0, monkeypatch) == 1                    # one more and it stops
    assert run(path, 0, monkeypatch) == 0
