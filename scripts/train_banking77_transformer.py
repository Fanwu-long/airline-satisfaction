"""Fine-tune a transformer intent classifier on pinned BANKING77.

Same protocol as the TF-IDF benchmark: fit/calibration/policy split of the official train
rows, one temperature on calibration, threshold selected on policy, official test scored once.
This writes a separate result file; the published TF-IDF aggregates are left untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from reviewflow.benchmark import (
    ACCEPTED_ERROR_TARGET,
    PROTOCOL_PATH,
    calibration_metrics,
    fit_temperature,
    held_back_review,
    library_versions,
    load_dataset,
    load_manifest,
    protocol_body_digest,
    review_budget_metrics,
    risk_coverage_curve,
    routing_metrics,
    select_threshold,
    select_threshold_crc,
    split_partitions,
    temperature_probabilities,
)

SEED = 20260214


class Encoded(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def encode(tokenizer, texts, max_length):
    return tokenizer(
        texts, truncation=True, padding="max_length", max_length=max_length, return_tensors=None
    )


@torch.no_grad()
def logits_for(model, loader, device):
    model.eval()
    chunks = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        chunks.append(model(**batch).logits.float().cpu())
    return torch.cat(chunks).numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("artifacts/reviewflow/transformer"))
    parser.add_argument(
        "--results", type=Path, default=Path("artifacts/reviewflow/transformer_results.json")
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if distributed:
        device = torch.device("cuda", local_rank)
    if rank == 0:
        print(f"device: {device} world_size: {world_size}")

    manifest = load_manifest(args.manifest)
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(
        args.data, manifest
    )
    split = split_partitions(train_labels)
    index = {label: position for position, label in enumerate(vocabulary)}

    def subset(name):
        rows = [split[name][i] for i in range(len(split[name]))]
        return [train_texts[i] for i in rows], [train_labels[i] for i in rows]

    fit_texts, fit_labels = subset("fit")
    cal_texts, cal_labels = subset("calibration")
    policy_texts, policy_labels = subset("policy")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    except (AttributeError, ValueError):
        # Some sentencepiece checkpoints fail fast-tokenizer conversion on this stack.
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(vocabulary)
    ).to(device)

    train_dataset = Encoded(
        encode(tokenizer, fit_texts, args.max_length), [index[label] for label in fit_labels]
    )
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, seed=args.seed)
        if distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=None if train_sampler else torch.Generator().manual_seed(args.seed),
    )
    eval_loaders = {
        name: DataLoader(
            Encoded(encode(tokenizer, texts, args.max_length), [index[label] for label in labels]),
            batch_size=64,
        )
        for name, (texts, labels) in {
            "calibration": (cal_texts, cal_labels),
            "policy": (policy_texts, policy_labels),
            "test": (test_texts, test_labels),
        }.items()
    }

    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / max(1, int(0.1 * total_steps)))
            * max(0.0, (total_steps - step) / total_steps)
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += float(loss.detach())
        if rank == 0:
            print(f"epoch {epoch + 1}/{args.epochs} loss {running / max(1, len(train_loader)):.4f}")
    train_seconds = time.perf_counter() - started
    if distributed:
        dist.barrier()
        model = model.module

    if rank != 0:
        if distributed:
            dist.destroy_process_group()
        return 0
    logits = {name: logits_for(model, loader, device) for name, loader in eval_loaders.items()}
    truth = {
        "calibration": np.array([index[label] for label in cal_labels]),
        "policy": np.array([index[label] for label in policy_labels]),
        "test": np.array([index[label] for label in test_labels]),
    }
    temperature = fit_temperature(logits["calibration"], truth["calibration"])
    print(f"temperature: {temperature:.4f}")

    probabilities = {name: temperature_probabilities(logits[name], temperature) for name in logits}
    primary = select_threshold(
        probabilities["policy"].max(axis=1),
        probabilities["policy"].argmax(axis=1) == truth["policy"],
        0.05,
    )
    crc = select_threshold_crc(
        probabilities["policy"].max(axis=1),
        probabilities["policy"].argmax(axis=1) == truth["policy"],
        ACCEPTED_ERROR_TARGET,
    )
    test_probabilities = probabilities["test"]
    test_correct = test_probabilities.argmax(axis=1) == truth["test"]
    crc_test = routing_metrics(test_probabilities, truth["test"], crc["tau"])
    crc_held = held_back_review(test_probabilities.max(axis=1), test_correct, crc["tau"])
    result = {
        "schema": "reviewflow.benchmark.v1",
        "protocol": {
            "document": "docs/reviewflow/BENCHMARK_PROTOCOL.md",
            "protocol_commit": "6dfde08e0c8481ae9994a10323c6a5574fc8b654",
            "protocol_sha256": protocol_body_digest(PROTOCOL_PATH.read_text(encoding="utf-8")),
            "protocol_digest_rule": "sha256 of body excluding Status: lines",
        },
        "model": {
            "id": args.model,
            "seed": args.seed,
            "kind": "fine-tuned transformer",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "temperature": round(temperature, 6),
            "train_seconds": round(train_seconds, 1),
            "device": str(device),
        },
        "dataset": manifest,
        "partitions": {
            "fit": int(len(fit_texts)),
            "calibration": int(len(cal_texts)),
            "policy": int(len(policy_texts)),
            "test": int(len(test_texts)),
        },
        "always_auto": {
            name: calibration_metrics(probabilities[name], truth[name]) for name in probabilities
        },
        "threshold": {
            "selected_on": "policy",
            "primary": {
                **primary,
                "policy": routing_metrics(probabilities["policy"], truth["policy"], primary["tau"]),
                "test": routing_metrics(test_probabilities, truth["test"], primary["tau"]),
                "held_back_review": held_back_review(
                    test_probabilities.max(axis=1), test_correct, primary["tau"]
                ),
            },
            "crc_rule": {**crc, "test": crc_test, "held_back_review": crc_held},
        },
        "review_budget": {
            "test": review_budget_metrics(
                test_probabilities.max(axis=1),
                test_correct,
                [f"test-{i:05d}" for i in range(len(test_texts))],
            )
        },
        "risk_coverage": risk_coverage_curve(test_probabilities, truth["test"]),
        "runtime": library_versions(),
        "torch": torch.__version__,
        "command": "scripts/train_banking77_transformer.py",
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    test_metrics = result["always_auto"]["test"]
    routed = result["threshold"]["primary"]["test"]
    if distributed:
        dist.destroy_process_group()
    print(
        json.dumps(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_error": test_metrics["error_rate"],
                "test_ece": test_metrics["ece"],
                "tau": routed["tau"],
                "coverage": routed["coverage"],
                "accepted_error": routed["accepted_error"],
                "held_back": result["threshold"]["primary"]["held_back_review"]["held_back_count"],
                "train_seconds": result["model"]["train_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
