# Experiment 2 diagnostics (2026-11-06)

Portable evidence is in `results/codebert/milestone_random_pilot/`:
`train_only_capacity.json` and `input_integrity.json`. Full decoded audit inputs
and diagnostic checkpoints remain local under ignored `data/`.

The original Random pilot, checkpoint, predictions and metric table are retained
unchanged. These diagnostics investigate input visibility and learning capacity;
they do not add held-out performance results or select a sampling strategy.

## Input and label alignment

`scripts/diagnose_codebert.py audit` checks prepared queries, snapshot identifiers,
summary text and binary labels against the training pair file. It also reproduces
the exact 512-token model input and hashes the encoded IDs.

- All 56 Random training pairs passed query/snapshot/summary/gold alignment.
- All 56 encoded inputs are distinct. No encoded input has conflicting labels.
- Input-audit token hashes match the actual model encoder's IDs in unit tests.
- No dataset download, test-row access, or input-policy change was performed.

The current prefix policy omits substantial structure. Among 13 retrieved dev
gold files, 12 lose some signature/class-style marker lines. All five issue
prefixes and all 13 retrieved gold summaries are token-truncated, as previously
reported. Marker counts are **textual heuristics**, not AST-precise coverage:
docstrings may contain code examples, and counts do not establish relevance.
The audit stores decoded visible inputs for inspection.

Among 14 training gold occurrences, five have no such markers in their full
summary; four are valid `__init__.py` files, and one is the previously documented
Python 2 parse fallback. This distinguishes summaries with no declared structure
from structure lost during token truncation. No affected positive was removed.

## Train-only overfit check

The first training issue, DataDog__integrations-core-10093, was fixed in original
data order before fitting. Its one positive and three originally sampled Random
negatives were repeated. The model starts afresh from the pinned pretrained
CodeBERT checkpoint, not from the earlier pilot checkpoint.

Both encoder and head are optimized with BCE, AdamW learning rate 2e-5, weight
decay 0.01, microbatch 1/accumulation 4, the original 512/192 token policy and seed
42. All dropout is disabled by eval mode while keeping gradients enabled, to
reduce noise in this capacity diagnostic. This is an explicit diagnostic change,
not a replacement condition for the proposed three-way experiment.

The predefined maximum is 30 updates, measured every five updates. Stop early
only if all four training pairs are correctly classified, minimum-positive minus
maximum-negative logit is at least 0.5, and BCE is at most half the initial BCE.
An all-negative classifier's 75% accuracy does not pass this gate. No dev/test
evaluation or selection is performed.

| Same four training pairs | Initial | After 10 updates |
|---|---:|---:|
| BCE | 0.71416 | 0.14533 |
| Classification accuracy | 0.25 | 1.00 |
| Minimum-positive minus maximum-negative logit | -0.01705 | 3.51715 |
| Positive probability | 0.51718 | 0.65445 |
| Mean negative probability | 0.51926 | 0.05110 |

The gate passed at update 10, after 40 presentations of four repeatedly trained
pairs. The run stopped at that point and took 56.58 seconds excluding model load
and final checkpoint serialization. These are memorization/capacity results,
not validation accuracy or evidence of generalization.

## Interpretation and next implementation checkpoint

The tested labels/inputs are aligned, and the model/loss/optimizer path can learn
the fixed four-pair set. This reduces concern about an entirely broken gradient
path or an input collision; it does not certify absence of all bugs or explain
the poor dev scores causally. The original pilot exposed 40 of 56 different
training pairs, whereas this diagnostic repeated four pairs ten times.

Before the full negative-sampling experiment:

1. Implement a separately versioned compact-summary policy with explicit budgets
   for path, docstrings, classes and signatures. Inspect coverage across a file
   rather than relying entirely on its prefix. Choose content without patch/gold
   information and keep the final joint input at 512 tokens. Preserve AST-v1 and
   the original pilot artifacts for comparison/provenance.
2. Define and test an explicit lexical-header fallback for unsupported historical
   syntax, without executing source or silently excluding positives. Keep its
   status distinct from successful AST extraction.
3. Validate the representation on fixed training examples and inspect its actual
   tokenized inputs. Do not optimize the summary policy against the same five
   dev scores or reuse a model trained under a different input policy.
4. Use sufficient pair coverage and repeated passes in a bounded larger pilot
   to choose a shared training budget. Provision/measure GPU throughput before
   scheduling long runs.
5. Start each Random/Hard/Mixed arm from the same pretrained initialization and
   seed; match positives, batch/accumulation, updates and representation policy.
   Keep test reserved for final evaluation.

## Reproduction and evidence

```powershell
./.venv/Scripts/python.exe scripts/diagnose_codebert.py audit --output-dir data/processed/codebert/diagnostics_42/input_audit
./.venv/Scripts/python.exe scripts/diagnose_codebert.py overfit --output-dir data/processed/codebert/diagnostics_42/overfit --max-updates 30
./.venv/Scripts/python.exe -m pytest tests/test_codebert_neural.py -q
```

Outputs require new directories. Input audit uses existing prepared train/dev
files; overfit reads only the train file. Model/tokenizer loading is cache-only.
Neural unit tests passed all 12 cases, including majority-class rejection,
capacity success criteria and exact token-audit/model parity. Teammate-owned
tracked files remain unchanged.

Evidence under `data/processed/codebert/diagnostics_42/`:

- `input_audit/input_audit.json`: visibility, decoded inputs, pair integrity.
- `overfit/{overfit.json,overfit_training.jsonl}`: gate, configuration, losses/logits.
- `overfit/final/`: diagnostic-only final checkpoint, not a deployable selected model.
