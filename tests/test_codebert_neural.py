"""Offline tiny RoBERTa tests. These random weights are NOT pretrained CodeBERT."""

import copy
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tokenizers import ByteLevelBPETokenizer
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from experiments.bm25.bm25 import RankedFile
from experiments.codebert.data import evaluate_instances, load_prepared, load_training_pairs
from experiments.codebert.diagnostics import inspect_pair, classification_stats, capacity_passed
from experiments.codebert.model import CodeBERTCrossEncoder, NeuralScorer
from experiments.codebert.run import PreparedInstance, prepared_record
from experiments.codebert.summary import summarize_file
from experiments.codebert.training import TrainConfig, seed_everything, train


@pytest.fixture
def model(tmp_path):
    torch.set_num_threads(1)
    seed_everything(42)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(["parser indentation database timeout def process value path.py"],
                            vocab_size=280, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    bpe.save_model(str(tmp_path))
    tokenizer = RobertaTokenizerFast(vocab_file=str(tmp_path / "vocab.json"),
                                     merges_file=str(tmp_path / "merges.txt"), model_max_length=512)
    config = RobertaConfig(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, max_position_embeddings=514,
                           hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                           pad_token_id=1, bos_token_id=0, eos_token_id=2)
    result = CodeBERTCrossEncoder(RobertaModel(config), tokenizer, dropout=0)
    result.model_id = "TEST_ONLY_random_tiny_roberta"
    result.revision = "test"
    return result


def metrics(model):
    return {"recall_at_5": 0.5, "reciprocal_rank": 0.5}


def pairs():
    return [
        {"query": "parser error", "file_summary": "path.py def process(value)", "label": 1},
        {"query": "parser error", "file_summary": "database timeout", "label": 0},
    ]


def test_encoding_respects_pair_budget_and_padding(model):
    encoded = model.encode_pairs(["issue " * 1000, "short"], ["code " * 1000, "path.py"])
    assert encoded["input_ids"].shape == (2, 512)
    first = encoded["input_ids"][0].tolist()
    assert first[0] == model.tokenizer.bos_token_id
    assert first[-1] == model.tokenizer.eos_token_id
    assert first.count(model.tokenizer.eos_token_id) == 3
    assert encoded["attention_mask"][1].sum() < 512
    assert torch.isfinite(model(**encoded)).all()
    with pytest.raises(ValueError, match="nonempty"):
        model.encode_pairs([], [])


def test_bce_updates_encoder_head_and_reload_is_identical(model, tmp_path):
    encoder_before = model.encoder.encoder.layer[0].attention.self.query.weight.detach().clone()
    head_before = model.head.weight.detach().clone()
    report = train(model, pairs(), TrainConfig(updates=1, accumulation_steps=2, eval_every=1),
                   output_dir=tmp_path / "run", evaluate=metrics)
    assert not torch.equal(encoder_before, model.encoder.encoder.layer[0].attention.self.query.weight)
    assert not torch.equal(head_before, model.head.weight)
    assert report["pair_presentations"] == 2
    assert report["history"][0]["grad_norm"] > 0
    restored = CodeBERTCrossEncoder.load_checkpoint(tmp_path / "run/best")
    texts = [summarize_file("path.py", "def process(value): pass")]
    before = NeuralScorer(model)("parser error", texts)
    after = NeuralScorer(restored)("parser error", texts)
    assert before == pytest.approx(after, abs=1e-7)
    assert restored.model_id == "TEST_ONLY_random_tiny_roberta"


def test_accumulation_matches_equivalent_batch_without_dropout(model, tmp_path):
    second = copy.deepcopy(model)
    config = dict(updates=1, eval_every=1, weight_decay=0)
    train(model, pairs(), TrainConfig(batch_size=1, accumulation_steps=2, **config),
          output_dir=tmp_path / "micro", evaluate=metrics)
    train(second, pairs(), TrainConfig(batch_size=2, accumulation_steps=1, **config),
          output_dir=tmp_path / "batch", evaluate=metrics)
    # Compare gradients directly: Adam can magnify near-zero floating-point
    # differences, so parameter equality alone is a weaker equivalence check.
    for name, parameter in model.named_parameters():
        other = dict(second.named_parameters())[name]
        if parameter.grad is None:
            assert other.grad is None
        else:
            assert torch.allclose(parameter.grad, other.grad, atol=1e-6, rtol=1e-4), name


def test_cpu_rejects_cuda_mixed_precision(model, tmp_path):
    with pytest.raises(ValueError, match="CUDA"):
        train(model, pairs(), TrainConfig(precision="fp16"), output_dir=tmp_path / "invalid", evaluate=metrics)
    assert not (tmp_path / "invalid").exists()


def test_dev_selection_keeps_best_checkpoint_not_last(model, tmp_path):
    values = iter([0.8, 0.2])
    report = train(model, pairs(), TrainConfig(updates=2, accumulation_steps=1, eval_every=1),
                   output_dir=tmp_path / "selected",
                   evaluate=lambda m: {"recall_at_5": next(values), "reciprocal_rank": 0.5})
    assert report["best_update"] == 1
    metadata = json.loads((tmp_path / "selected/best/reranker.json").read_text())
    assert metadata["metadata"]["update"] == 1


def test_prepared_loader_evaluation_and_split_guard(model, tmp_path):
    instance = PreparedInstance("dev-1", "owner/repo", "a" * 40, "parser error",
        (summarize_file("a.py", "def process(): pass"), summarize_file("b.py", "pass")),
        ("b.py",), (RankedFile("a.py", 2.0, 1),))
    path = tmp_path / "instances.jsonl"
    path.write_text(json.dumps(prepared_record(instance)) + "\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"split": "dev"}))
    loaded, _ = load_prepared(path, expected_split="dev")
    summary, records = evaluate_instances(model, loaded)
    assert summary["evaluated_instances"] == 1
    assert summary["metrics"]["recall_at_30"] == summary["baseline_metrics"]["recall_at_30"] == 0
    assert records[0]["gold_files"] == ["b.py"]
    with pytest.raises(ValueError, match="Expected test"):
        load_prepared(path, expected_split="test")
    with pytest.raises(ValueError, match="train manifest"):
        load_training_pairs(path, "random")


def test_training_reader_checks_strategy_seed_and_pair_budget(tmp_path):
    path = tmp_path / "random.jsonl"
    record = {"instance_id": "train-1", "strategy": "random", "seed": 42,
              "query": "parser error", "pairs": [
                  {"path": f"{i}.py", "file_summary": "def parse(): pass", "label": int(i == 0)}
                  for i in range(4)]}
    (tmp_path / "manifest.json").write_text(json.dumps({"split": "train", "seed": 42}))
    path.write_text(json.dumps(record) + "\n")
    flattened, ids = load_training_pairs(path, "random")
    assert len(flattened) == 4 and ids == {"train-1"}
    assert all(pair["query"] == "parser error" for pair in flattened)
    with pytest.raises(ValueError, match="strategy"):
        load_training_pairs(path, "hard")
    record["seed"] = 0
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="seed"):
        load_training_pairs(path, "random")
    record["seed"] = 42
    record["pairs"].pop()
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="three negatives"):
        load_training_pairs(path, "random")


def test_input_audit_reproduces_exact_model_tokens(model):
    import hashlib
    query = "parser error " * 500
    summary = "path.py\ndef process(value):\n" + "documentation " * 500
    audit = inspect_pair(model.tokenizer, query, summary)
    batch = model.encode_pairs([query], [summary])
    ids = batch["input_ids"][0].tolist()
    actual = hashlib.sha256(b"".join(int(i).to_bytes(4, "little") for i in ids)).hexdigest()
    assert audit["encoded_sha256"] == actual
    assert audit["pair_tokens"] == 512
    assert audit["query_truncated"] and audit["summary_truncated"]
    assert audit["header_markers_visible"] == audit["header_markers_total"] == 1


def test_capacity_gate_rejects_majority_class_and_accepts_separation():
    labels = torch.tensor([1., 0., 0., 0.])
    collapsed = classification_stats(torch.tensor([-2., -2., -2., -2.]), labels)
    assert collapsed["accuracy"] == 0.75
    assert not capacity_passed(collapsed, collapsed["loss"])
    separated = classification_stats(torch.tensor([5., -5., -5., -5.]), labels)
    assert separated["accuracy"] == 1.0 and separated["margin"] == 10
    assert capacity_passed(separated, collapsed["loss"])
    weak = classification_stats(torch.tensor([0.01, -0.01, -0.01, -0.01]), labels)
    assert weak["accuracy"] == 1.0
    assert not capacity_passed(weak, collapsed["loss"])


@pytest.mark.parametrize("logits,labels", [
    ([float("nan"), 0.], [1., 0.]),
    ([1., 0.], [1., 2.]),
    ([1., 0.], [1., 1.]),
])
def test_capacity_stats_reject_invalid_batches(logits, labels):
    with pytest.raises(ValueError):
        classification_stats(torch.tensor(logits), torch.tensor(labels))
