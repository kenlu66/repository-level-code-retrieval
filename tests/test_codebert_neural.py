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
from experiments.codebert.training import (
    TrainConfig, listwise_groups, listwise_softmax_loss, pairwise_logistic_loss,
    ranking_comparisons, seed_everything, train,
)
from experiments.codebert.truncation import InputConfig, PairInputEncoder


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


def test_pairwise_loss_and_gradient_direction():
    pos = torch.tensor([2.0], requires_grad=True)
    neg = torch.tensor([-1.0], requires_grad=True)
    loss = pairwise_logistic_loss(pos, neg)
    assert loss.item() < pairwise_logistic_loss(neg, pos).item()
    loss.backward()
    assert pos.grad.item() < 0 < neg.grad.item()
    assert pos.grad.item() == pytest.approx(-neg.grad.item())


def test_pairing_reuses_all_negatives_and_matches_same_issue():
    items = [
        {"instance_id": issue, "query": issue, "label": label, "file_summary": f"{label}-{index}"}
        for issue in ("a", "b") for label, count in ((0, 6), (1, 2)) for index in range(count)
    ]
    comparisons = ranking_comparisons(items, seed=42)
    assert comparisons == ranking_comparisons(items, seed=42)
    assert comparisons != ranking_comparisons(items, seed=43)
    assert all(p["instance_id"] == n["instance_id"] and p["label"] == 1 and n["label"] == 0
               for p, n in comparisons)
    assert {id(n) for _, n in comparisons} == {id(item) for item in items if item["label"] == 0}
    assert [sum(p is item for p, _ in comparisons) for item in items if item["label"] == 1] == [3] * 4


def test_pairwise_epoch_counts_partial_accumulation_groups(model, tmp_path):
    positive, negative = pairs()
    items = [{**positive, "instance_id": "train-1"}] + [
        {**negative, "file_summary": f"negative {i}", "instance_id": "train-1"} for i in range(3)
    ]
    config = TrainConfig(objective="pairwise", epochs=2, batch_size=1, accumulation_steps=2)
    report = train(model, items, config, output_dir=tmp_path / "pairwise", evaluate=metrics)
    assert report["examples_per_epoch"] == 3
    assert report["optimizer_updates_per_epoch"] == 2
    assert report["optimizer_updates"] == 4
    assert report["comparison_presentations"] == 6
    assert report["issue_file_inputs_processed"] == 12
    assert [row["examples_in_update"] for row in report["history"]] == [2, 1, 2, 1]
    assert [row["update"] for row in report["history"] if "dev_metrics" in row] == [2, 4]


def test_listwise_loss_handles_multiple_positives_and_is_permutation_invariant():
    logits = torch.tensor([1.0, -0.5, 0.5, -1.0], requires_grad=True)
    labels = torch.tensor([1, 0, 1, 0])
    loss = listwise_softmax_loss(logits, labels)
    improved = listwise_softmax_loss(logits.detach() + torch.tensor([1.0, -1.0, 1.0, -1.0]), labels)
    order = torch.tensor([3, 1, 0, 2])
    assert improved < loss
    assert listwise_softmax_loss(logits[order], labels[order]) == pytest.approx(loss.item())
    assert listwise_softmax_loss(logits + 100, labels) == pytest.approx(loss.item())
    loss.backward()
    assert logits.grad[labels == 0].gt(0).all()


def test_listwise_groups_keep_issues_separate_and_validate_queries():
    items = [
        {"instance_id": issue, "query": issue, "label": label, "file_summary": f"{issue}-{label}-{i}"}
        for issue in ("a", "b") for label, count in ((0, 3), (1, 1)) for i in range(count)
    ]
    groups = listwise_groups(items)
    assert [[pair["instance_id"] for pair in group] for group in groups] == [["a"] * 4, ["b"] * 4]
    assert all({pair["label"] for pair in group} == {0, 1} for group in groups)
    items[0]["query"] = "different"
    with pytest.raises(ValueError, match="inconsistent issue text"):
        listwise_groups(items)


def test_listwise_epoch_uses_issue_units_and_counts_model_inputs(model, tmp_path):
    positive, negative = pairs()
    items = []
    for issue, positives in (("train-1", 1), ("train-2", 2), ("train-3", 1)):
        items.extend({**positive, "file_summary": f"{issue} positive {i}", "instance_id": issue}
                     for i in range(positives))
        items.extend({**negative, "file_summary": f"{issue} negative {i}", "instance_id": issue}
                     for i in range(3 * positives))
    config = TrainConfig(objective="listwise", epochs=1, batch_size=1, accumulation_steps=2,
                         listwise_file_batch_size=2)
    report = train(model, items, config, output_dir=tmp_path / "listwise", evaluate=metrics)
    assert report["example_unit"] == "issue_list"
    assert report["examples_per_epoch"] == 3
    assert report["optimizer_updates_per_epoch"] == 2
    assert report["optimizer_updates"] == 2
    assert report["issue_list_presentations"] == 3
    assert report["issue_file_inputs_processed"] == len(items) == 16
    assert report["minimum_list_size"] == 4
    assert report["maximum_list_size"] == 8
    assert report["activation_checkpointed_inputs"] == 16
    assert report["encoder_forward_input_computations"] == 32
    assert [row["examples_in_update"] for row in report["history"]] == [2, 1]
    assert all(row["grad_norm"] > 0 for row in report["history"])
    assert report["train_config"]["listwise_temperature"] == 1.0


def test_query_aware_retains_late_signature_and_query_tail(model, tmp_path):
    path = "nested/" * 30 + "client.py"
    signature = "def Client.connectDB(timeout):"
    query = "Start failure " + "noise " * 200 + "\nTraceback: Client.connectDB"
    summary = f"{path}\n" + "This is unrelated. " * 300 + "\nclass Global():\n"
    summary += signature + "\nTimeout during database connection."
    prefix = inspect_pair(model.tokenizer, query, summary)
    model.input_encoder = PairInputEncoder(model.tokenizer, InputConfig(truncation="query_aware"))
    audit = inspect_pair(model.tokenizer, query, summary, input_encoder=model.input_encoder)
    assert prefix["function_signatures_retained"] == 0
    assert audit["function_signatures_retained"] == 1
    assert audit["filename_retained"] and not audit["full_path_retained"]
    assert "class Global" in audit["visible_summary"]
    assert signature in audit["visible_summary"]
    assert "Timeout during database connection." in audit["visible_summary"]
    assert "Start failure" in audit["visible_query"] and "Client.connectDB" in audit["visible_query"]
    assert audit["pair_tokens"] <= 512 < audit["untruncated_pair_tokens"]
    before = model.encode_pairs([query], [summary])["input_ids"]
    model.save_checkpoint(tmp_path / "query_aware")
    restored = CodeBERTCrossEncoder.load_checkpoint(tmp_path / "query_aware")
    assert restored.input_settings() == model.input_settings()
    assert torch.equal(before, restored.encode_pairs([query], [summary])["input_ids"])


def test_query_aware_uses_full_issue_and_splits_identifiers(model):
    encoder = PairInputEncoder(model.tokenizer, InputConfig(truncation="query_aware"))
    query = "opening context " + "prefix " * 200 + "read HTTP response " + "suffix " * 200
    target = "def readHTTPResponse(value):"
    lines = [f"def unrelated_{i}(value):" for i in range(120)]
    summary = "x.py\n" + "\n".join([*lines, target])
    audit = inspect_pair(model.tokenizer, query, summary, input_encoder=encoder)
    assert "read HTTP response" not in audit["visible_query"]
    assert target in audit["visible_summary"]
    assert audit["function_signatures_retained"] > 1
    assert audit["pair_tokens"] <= 512
    _, tokens = encoder.select("short complaint", "pkg/legacy.py")
    assert model.tokenizer.decode(tokens) == "pkg/legacy.py"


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
