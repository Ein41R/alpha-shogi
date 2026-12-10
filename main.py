"""Run the trained policy on a start position or a supplied SFEN."""

import argparse
from pathlib import Path

import cshogi
import numpy as np
import torch

from config.modelConfig import alphaShogiConfig
from config.torchConfig import device
from model.alphaShogi import alphaShogi
from util.visualize_positions import render_board, render_hands


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/alpha_shogi.pt")
    parser.add_argument("--sfen", help="SFEN position; defaults to the standard start position")
    parser.add_argument("--no-color", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train first with `python train.py`."
        )

    board = cshogi.Board()
    if args.sfen:
        board.set_sfen(args.sfen)
    packed_sfen = np.empty(32, dtype=np.uint8)
    board.to_psfen(packed_sfen)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = alphaShogiConfig()
    for key, value in checkpoint.get("model_config", {}).items():
        setattr(config, key, value)
    model = alphaShogi(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    move = model.generate(
        torch.as_tensor(packed_sfen, dtype=torch.long, device=device), board
    )
    print(render_hands(board, color=not args.no_color))
    print(render_board(board, color=not args.no_color))
    print(f"\nSFEN: {board.sfen()}")
    print(f"Policy move: {cshogi.move_to_usi(move)}")
    print(f"Legal moves: {len(list(board.legal_moves))}")


if __name__ == "__main__":
    main()
