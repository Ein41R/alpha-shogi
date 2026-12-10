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
from util.logger import configure_logger
from util.logger import logger

from model.alphaShogi import alphaShogi, alphaShogiConfig
import os


torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn
logger.INFO(f"Using device: {device} with dtype {dtype}")


INPUT_FILEPATH = "data/slices/"
PLOT_FILEPATH = "training_plots/training_loss.png"

def sampleByStd(probs: torch.Tensor) -> list[int]:
    """
    Sample from probabilities by standard deviation of the legal-action probabilities.
    returns list of indecies


def build_batch(records, indices, board, device):
    """Decode records, targets, and per-position legal masks for one batch."""
    packed_sfens = np.empty((len(indices), 32), dtype=np.uint8)
    targets = np.empty(len(indices), dtype=np.int64)
    legal_mask = torch.zeros(
        (len(indices), Formatter.N_ACTIONS), dtype=torch.bool, device=device
    )

if __name__ == "__main__":
    logmode = "DEBUG"  # "INFO" or "DEBUG" or ukuk
    configure_logger(logmode)
    print(f"\x1b[38;5;196m LOGGER SET TO LOGMODE [\033[0m{logmode}\x1b[38;5;196m] \033[0m")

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
