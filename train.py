"""Train the Alpha-Shogi policy by predicting recorded expert moves."""

import argparse
import json
from pathlib import Path

import cshogi
import numpy as np
import torch
from torch.nn import functional as F

from config.modelConfig import alphaShogiConfig
from config.torchConfig import device
from model.alphaShogi import alphaShogi
from util.formatter import Formatter
from util.logger import configure_logger, logger
from util.sfenParser import Parser


def build_batch(records, indices, board, device):
    """Decode records, targets, and per-position legal masks for one batch."""
    packed_sfens = np.empty((len(indices), 32), dtype=np.uint8)
    targets = np.empty(len(indices), dtype=np.int64)
    legal_mask = torch.zeros(
        (len(indices), Formatter.N_ACTIONS), dtype=torch.bool, device=device
    )

    for row, record_index in enumerate(indices):
        record = records[int(record_index)]
        packed_sfens[row] = record["sfen"]
        board.set_psfen(record["sfen"])
        target_move = int(board.move_from_psv(int(record["move"])))
        target = Formatter.move_to_index(target_move)
        legal_indices = Formatter.legal_action_indices(board)
        if target not in legal_indices:
            raise ValueError(
                f"Teacher move is not legal at dataset record {record_index}: "
                f"{cshogi.move_to_usi(target_move)}"
            )
        targets[row] = target
        legal_mask[row, legal_indices] = True

    features = torch.as_tensor(packed_sfens, dtype=torch.long, device=device)
    target_tensor = torch.as_tensor(targets, dtype=torch.long, device=device)
    return features, target_tensor, legal_mask


@torch.no_grad()
def evaluate(model, records, indices, batch_size, board, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        features, targets, legal_mask = build_batch(records, batch_indices, board, device)
        logits = model(features).masked_fill(~legal_mask, -torch.inf)
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == targets).sum().item())
        seen += len(batch_indices)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def train(args):
    configure_logger("INFO")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    logger.INFO(f"Device: {device}")

    data_path = Path(args.data)
    files = [data_path] if data_path.is_file() else sorted(data_path.glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"No PackedSfenValue .bin files found at {data_path}")
    records = Parser().parseFile(files[0])
    if len(records) < 2:
        raise ValueError(f"Need at least two records in {files[0]}")

    record_count = min(len(records), args.limit_records) if args.limit_records else len(records)
    rng = np.random.default_rng(args.seed)
    selected = rng.permutation(len(records))[:record_count]
    rng.shuffle(selected)
    validation_count = max(1, int(record_count * args.validation_fraction))
    validation_indices = selected[:validation_count]
    training_indices = selected[validation_count:]
    if len(training_indices) == 0:
        raise ValueError("The selected dataset is too small for the validation split")

    model = alphaShogi(alphaShogiConfig()).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    board = cshogi.Board()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")

    logger.INFO(
        f"Dataset: {files[0]} | train={len(training_indices)} "
        f"validation={len(validation_indices)} | action_count={Formatter.N_ACTIONS}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(training_indices)
        train_loss_sum = 0.0
        train_correct = 0
        train_seen = 0

        for start in range(0, len(training_indices), args.batch_size):
            batch_indices = training_indices[start : start + args.batch_size]
            features, targets, legal_mask = build_batch(
                records, batch_indices, board, device
            )
            logits = model(features).masked_fill(~legal_mask, -torch.inf)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            count = len(batch_indices)
            train_loss_sum += float(loss.detach().item()) * count
            train_correct += int((logits.detach().argmax(dim=-1) == targets).sum().item())
            train_seen += count

        validation_loss, validation_accuracy = evaluate(
            model, records, validation_indices, args.batch_size, board, device
        )
        train_loss = train_loss_sum / train_seen
        train_accuracy = train_correct / train_seen
        logger.INFO(
            f"Epoch {epoch}/{args.epochs}: "
            f"train loss={train_loss:.4f}, train top-1={train_accuracy:.3%}, "
            f"validation loss={validation_loss:.4f}, "
            f"validation top-1={validation_accuracy:.3%}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "n_src": model.config.n_src,
                        "n_emb": model.config.n_emb,
                        "n_tgt": model.config.n_tgt,
                        "dropout": model.config.dropout,
                    },
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "seed": args.seed,
                },
                output_path,
            )

    history_path = output_path.with_suffix(".json")
    history_path.write_text(
        json.dumps(
            {
                "dataset": str(files[0]),
                "records_used": record_count,
                "training_records": len(training_indices),
                "validation_records": len(validation_indices),
                "best_validation_loss": best_validation_loss,
                "checkpoint": str(output_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.INFO(f"Saved best checkpoint to {output_path}")
    logger.INFO(f"Saved run summary to {history_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="PackedSfenValue file or directory")
    parser.add_argument("--output", default="checkpoints/alpha_shogi.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-records", type=int, default=10000,
                        help="Deterministically sample this many records; 0 uses all records")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.limit_records < 0:
        parser.error("--limit-records must be non-negative")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    return args


if __name__ == "__main__":
    train(parse_args())
