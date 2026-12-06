"""SelectiveNet-style joint rejection head (Geifman & El-Yaniv, ICML 2019).

A DistilBERT encoder feeds a classifier head and a selection head. Training uses the
coverage-constrained loss with target coverage c; routing then applies the same Wilson-bound
threshold rule on the selection score. Three seeds, same four-way split as the other runs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from reviewflow.benchmark import (
    ACCEPTED_ERROR_TARGET,
    TAU_STEP,
    library_versions,
    load_dataset,
    load_manifest,
    protocol_body_digest,
    split_partitions,
    wilson_interval,
)

BASE_SEED = 20260214
OUT = Path("research/reviewflow/exp_v2/selectivenet.json")
V2_PROTOCOL = Path(__file__).resolve().parents[1] / "docs/reviewflow/EXP_V2_PROTOCOL.md"


def v2_protocol_digest() -> str:
    return protocol_body_digest(V2_PROTOCOL.read_text(encoding="utf-8"))


class SelectiveNet(nn.Module):
    def __init__(self, backbone: str, classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        hidden = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden, classes)
        self.selector = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)
        )

    def forward(self, **batch):
        pooled = self.encoder(**batch).last_hidden_state[:, 0]
        return self.classifier(pooled), self.selector(pooled).squeeze(-1)


class Encoded(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def encode(tokenizer, texts, max_length=64):
    return tokenizer(texts, truncation=True, padding="max_length", max_length=max_length)


@torch.no_grad()
def scores_for(model, loader, device):
    model.eval()
    logits, selections = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        out, sel = model(**batch)
        logits.append(out.float().cpu())
        selections.append(sel.float().cpu())
    return torch.cat(logits).numpy(), torch.cat(selections).numpy()


def select_threshold_on_scores(scores: np.ndarray, correct: np.ndarray, target: float) -> dict:
    candidates = np.round(np.arange(0.0, 1.0 + TAU_STEP / 2, TAU_STEP), 4)
    best = None
    for tau in candidates:
        accepted = scores >= tau
        count = int(accepted.sum())
        if count == 0:
            continue
        errors = int((~correct[accepted]).sum())
        interval = wilson_interval(errors, count)
        upper = interval[1] if interval else 1.0
        if upper <= target + 1e-12:
            coverage = count / len(scores)
            if best is None or coverage > best["coverage"] + 1e-12:
                best = {
                    "tau": float(tau),
                    "coverage": coverage,
                    "upper": upper,
                    "errors": errors,
                    "count": count,
                }
    if best is None:
        return {
            "tau": 1.0,
            "feasible": False,
            "coverage": 0.0,
            "accepted_error": None,
            "wilson_upper": None,
        }
    return {
        "tau": best["tau"],
        "feasible": True,
        "coverage": round(best["coverage"], 4),
        "accepted_error": round(best["errors"] / best["count"], 4),
        "wilson_upper": round(best["upper"], 4),
    }


def curve_from_scores(scores: np.ndarray, correct: np.ndarray, points: int = 200) -> dict:
    """Risk-coverage by descending selection score, not by a fake probability matrix."""
    order = np.argsort(-scores, kind="stable")
    ordered = correct[order]
    errors = np.cumsum(~ordered)
    sizes = np.unique(np.linspace(1, len(scores), points).astype(int))
    return {
        "coverage": [round(float(size / len(scores)), 4) for size in sizes],
        "risk": [round(float(errors[size - 1] / size), 4) for size in sizes],
    }


def run_seed(data: Path, manifest: dict, seed: int, target_coverage: float, epochs: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels)
    index = {label: position for position, label in enumerate(vocabulary)}
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = SelectiveNet("distilbert-base-uncased", len(vocabulary)).to(device)

    fit_texts = [train_texts[i] for i in split["fit"]]
    fit_y = [index[train_labels[i]] for i in split["fit"]]
    train_loader = DataLoader(
        Encoded(encode(tokenizer, fit_texts), fit_y),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    ce = nn.CrossEntropyLoss(reduction="none")
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits, selection = model(**batch)
            per_sample = ce(logits, labels)
            selected = torch.sigmoid(selection)
            coverage = selected.mean()
            covered_loss = (per_sample * selected).sum() / selected.sum().clamp_min(1e-6)
            penalty = torch.clamp(target_coverage - coverage, min=0.0) ** 2
            loss = covered_loss / target_coverage + 8.0 * penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    def block(rows):
        texts = [train_texts[i] for i in rows]
        truth = np.array([index[train_labels[i]] for i in rows])
        loader = DataLoader(Encoded(encode(tokenizer, texts), list(truth)), batch_size=64)
        logits, selection = scores_for(model, loader, device)
        return logits, torch.sigmoid(torch.tensor(selection)).numpy(), truth

    _, cal_scores, cal_y = block(split["calibration"])
    _, policy_scores, policy_y = block(split["policy"])
    policy_correct = (policy_scores >= 0) & (policy_y >= 0)  # placeholder to keep types

    logits_test, test_scores, test_y = block(range(len(test_texts)))

    # correctness comes from classifier argmax; recompute on all splits
    def correctness(rows):
        logits, _, truth = block(rows)
        return (logits.argmax(axis=1) == truth).astype(bool)

    policy_correct = correctness(split["policy"])
    test_correct = logits_test.argmax(axis=1) == test_y
    rule = select_threshold_on_scores(policy_scores, policy_correct, ACCEPTED_ERROR_TARGET)
    accepted = test_scores >= rule["tau"]
    coverage = float(accepted.mean()) if rule["feasible"] else 0.0
    errors = int((~test_correct[accepted]).sum()) if accepted.any() else 0
    interval = wilson_interval(errors, int(accepted.sum())) if accepted.any() else None
    order = np.argsort(test_scores)  # lowest selection first: the review queue
    size = max(1, int(round(0.2 * len(test_scores))))
    total_errors = int((~test_correct).sum())
    captured = float((~test_correct[order[:size]]).sum()) / max(1, total_errors)
    own_tau = float(np.quantile(test_scores, 1.0 - target_coverage))
    own_accepted = test_scores >= own_tau
    own_errors = int((~test_correct[own_accepted]).sum()) if own_accepted.any() else 0
    own_interval = (
        wilson_interval(own_errors, int(own_accepted.sum())) if own_accepted.any() else None
    )
    curve = curve_from_scores(test_scores, test_correct)
    return {
        "seed": seed,
        "tau": rule["tau"],
        "feasible": rule["feasible"],
        "coverage": round(coverage, 4),
        "accepted_error": round(errors / max(1, int(accepted.sum())), 4),
        "wilson_upper": round(interval[1], 4) if interval else None,
        "capture_at_20pct": round(captured, 4),
        "risk_coverage_auc": round(float(np.trapezoid(curve["risk"], curve["coverage"])), 4),
        "own_target_coverage": round(float(own_accepted.mean()), 4),
        "own_accepted_error": round(own_errors / max(1, int(own_accepted.sum())), 4),
        "own_wilson_upper": round(own_interval[1], 4) if own_interval else None,
        "selection_curve": curve,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-coverage", type=float, default=0.9)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    rows = []
    for offset in args.seeds:
        seed = BASE_SEED + offset
        row = run_seed(args.data, manifest, seed, args.target_coverage, args.epochs)
        print({key: value for key, value in row.items() if key != "selection_curve"})
        rows.append(row)
    payload = {
        "schema": "reviewflow.exp_v2.selectivenet.v1",
        "seeds": [row["seed"] for row in rows],
        "target_coverage": args.target_coverage,
        "protocol_sha256": v2_protocol_digest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": library_versions(),
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
