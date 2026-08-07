"""Train and evaluate LG-TPR on episodic few-shot text classification data."""

import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from data_loader import KShotTaskSampler, MyDataset, get_label_dict
from encoder import MyModel
from losses import LGTPRLoss
from utils import apply_dataset_defaults, get_parser, validate_args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(args) -> torch.device:
    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda_device}")
    else:
        device = torch.device("cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device} was requested, but CUDA is unavailable")
    return device


def init_episode_sampler(args, mode: str) -> KShotTaskSampler:
    episode_counts = {
        "train": args.train_episodes,
        "valid": args.valid_episodes,
        "test": args.test_episodes,
    }
    if mode not in episode_counts:
        raise ValueError(f"Unknown data mode: {mode}")
    path = Path(args.data_file) / f"{mode}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {mode} split: {path}")
    dataset = MyDataset(str(path))
    return KShotTaskSampler(
        dataset,
        episodes_per_epoch=episode_counts[mode],
        n=args.num_shot,
        k=args.num_way,
        q=args.num_query,
        num_tasks=1,
    )


def _humanize_label(raw_label: str, id_to_label: Dict[int, str]) -> str:
    try:
        numeric_label = int(raw_label)
    except (TypeError, ValueError):
        numeric_label = None
    if numeric_label is not None and numeric_label in id_to_label:
        return id_to_label[numeric_label]
    return str(raw_label).replace("_", " ").replace("/", " ")


def prepare_episode(
    batch,
    id_to_label: Dict[int, str],
    device: torch.device,
) -> Tuple[List[str], List[str], torch.Tensor]:
    """Convert a sampled episode into model text, label names, and query targets."""
    support_set, query_set, episode_labels = batch
    episode_label_ids = [str(label) for label in episode_labels]
    label_to_local_id = {label: index for index, label in enumerate(episode_label_ids)}
    task_label_names = [
        _humanize_label(label, id_to_label) for label in episode_label_ids
    ]
    texts = [item["text"] for item in support_set]
    texts.extend(item["text"] for item in query_set)
    try:
        query_targets = [
            label_to_local_id[str(item["label"])] for item in query_set
        ]
    except KeyError as exc:
        raise ValueError(f"Query label {exc.args[0]!r} is not in the episode class set") from exc
    return (
        texts,
        task_label_names,
        torch.tensor(query_targets, dtype=torch.long, device=device),
    )


def run_episode(
    model: MyModel,
    objective: LGTPRLoss,
    batch,
    id_to_label: Dict[int, str],
    device: torch.device,
):
    texts, task_label_names, query_targets = prepare_episode(batch, id_to_label, device)
    outputs = model(texts, task_label_names)
    loss, loss_parts = objective(outputs, query_targets)
    predictions = outputs["dual_probabilities"].argmax(dim=-1)
    accuracy = (predictions == query_targets).float().mean()
    return loss, loss_parts, accuracy


def evaluate(
    model: MyModel,
    sampler: Iterable,
    objective: LGTPRLoss,
    id_to_label: Dict[int, str],
    device: torch.device,
    description: str,
) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "classification_loss": 0.0, "relation_loss": 0.0, "accuracy": 0.0}
    count = 0
    with torch.no_grad():
        for batch in tqdm(sampler, desc=description, leave=False):
            loss, loss_parts, accuracy = run_episode(
                model,
                objective,
                batch,
                id_to_label,
                device,
            )
            totals["loss"] += loss.item()
            totals["classification_loss"] += loss_parts["classification_loss"].item()
            totals["relation_loss"] += loss_parts["relation_loss"].item()
            totals["accuracy"] += accuracy.item()
            count += 1
    if count == 0:
        raise RuntimeError(f"{description} sampler produced no episodes")
    return {name: value / count for name, value in totals.items()}


def train(
    args,
    model: MyModel,
    train_sampler: Iterable,
    valid_sampler: Iterable,
    id_to_label: Dict[int, str],
    device: torch.device,
) -> Path:
    objective = LGTPRLoss(args.relation_loss_weight)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    parameter_groups = [
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and not any(term in name for term in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and any(term in name for term in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(parameter_groups, lr=args.learning_rate)
    total_steps = args.epochs * args.train_episodes
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(args.warmup_steps, total_steps),
        num_training_steps=total_steps,
    )

    checkpoint_path = Path(args.output_dir) / "best_model.pt"
    history_path = Path(args.output_dir) / "history.jsonl"
    best_accuracy = -1.0
    stale_epochs = 0

    with history_path.open("w", encoding="utf-8") as history_file:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_totals = {"loss": 0.0, "accuracy": 0.0}
            episode_count = 0
            for batch in tqdm(train_sampler, desc=f"train {epoch:03d}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                loss, _, accuracy = run_episode(
                    model,
                    objective,
                    batch,
                    id_to_label,
                    device,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                train_totals["loss"] += loss.item()
                train_totals["accuracy"] += accuracy.item()
                episode_count += 1

            if episode_count == 0:
                raise RuntimeError("Training sampler produced no episodes")
            train_metrics = {
                name: value / episode_count for name, value in train_totals.items()
            }
            valid_metrics = evaluate(
                model,
                valid_sampler,
                objective,
                id_to_label,
                device,
                "valid",
            )
            record = {
                "epoch": epoch,
                "train": train_metrics,
                "valid": valid_metrics,
            }
            history_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            history_file.flush()
            print(
                f"epoch={epoch:03d} "
                f"train_loss={train_metrics['loss']:.6f} "
                f"train_acc={train_metrics['accuracy']:.4f} "
                f"valid_loss={valid_metrics['loss']:.6f} "
                f"valid_acc={valid_metrics['accuracy']:.4f}"
            )

            if valid_metrics["accuracy"] > best_accuracy:
                best_accuracy = valid_metrics["accuracy"]
                stale_epochs = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "validation_accuracy": best_accuracy,
                    },
                    checkpoint_path,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"early stopping after {epoch} epochs")
                    break

    return checkpoint_path


def save_test_results(args, metrics: Dict[str, float]) -> None:
    output_dir = Path(args.output_dir)
    payload = {
        "experiment": args.experiment_name,
        "dataset": args.dataset,
        "data_file": args.data_file,
        "num_way": args.num_way,
        "num_shot": args.num_shot,
        "num_query": args.num_query,
        "seed": args.seed,
        **metrics,
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, ensure_ascii=False)
        output.write("\n")
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=payload.keys())
        writer.writeheader()
        writer.writerow(payload)


def main() -> None:
    args = apply_dataset_defaults(get_parser().parse_args())
    validate_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as output:
        json.dump(vars(args), output, indent=2, ensure_ascii=False)
        output.write("\n")

    set_seed(args.seed)
    device = resolve_device(args)
    print(f"device={device}")

    label_to_id = get_label_dict(args)
    if label_to_id is None:
        print(
            f"warning: no verbalizer dictionary for {args.dataset!r}; "
            "raw labels will be humanized"
        )
        label_to_id = {}
    id_to_label = {identifier: label for label, identifier in label_to_id.items()}

    train_sampler = init_episode_sampler(args, "train")
    valid_sampler = init_episode_sampler(args, "valid")
    test_sampler = init_episode_sampler(args, "test")
    model = MyModel(args).to(device)
    checkpoint_path = train(
        args,
        model,
        train_sampler,
        valid_sampler,
        id_to_label,
        device,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    objective = LGTPRLoss(args.relation_loss_weight)
    test_metrics = evaluate(
        model,
        test_sampler,
        objective,
        id_to_label,
        device,
        "test",
    )
    save_test_results(args, test_metrics)
    print(
        f"best_epoch={checkpoint['epoch']} "
        f"validation_acc={checkpoint['validation_accuracy']:.4f} "
        f"test_acc={test_metrics['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
