# Alpha-Shogi

A small supervised Shogi policy model trained from YaneuraOu `PackedSfenValue`
records. The model learns to predict the recorded move, and masks illegal moves
both while training and while playing. This is a practical baseline for learning
and experimentation; it is not an engine-strength or self-play claim.

## Requirements

Use the project virtual environment and install PyTorch, NumPy, and `cshogi`.
The repository's local environment also includes Matplotlib for the existing
visualization tools.

Training data should be one or more `.bin` files in `data/`, or supplied with
`--data PATH`. The expected record layout is the YaneuraOu
`PackedSfenValue` layout described in `util/sfenParser.py`.

## Train

```bash
python train.py --data data --limit-records 10000 --epochs 5
```

The default run samples 10,000 records reproducibly, holds out 10% for
validation, and writes the best validation checkpoint to
`checkpoints/alpha_shogi.pt` plus a JSON run summary. Use `--limit-records 0`
to process all available positions. Other useful options include
`--batch-size`, `--learning-rate`, `--seed`, and `--output`.

The supervised objective is legal-move-masked cross entropy. The network embeds
the 32 discrete PackedSfen bytes, predicts one of 14,256 source/destination/
promotion actions, and trains only among legal moves for each board position.

## Play one move

```bash
python main.py
python main.py --sfen 'lnsgkgsnl/1r5b1/p1ppppppp/1p7/9/2P4P1/PP1PPPP1P/1B5R1/LNSGKGSNL w - 1'
```

The default position is the standard initial board. The command displays the
board and the model's highest-scoring legal move in USI notation.

## Reproducible report

The scientific-style write-up is [docs/alpha_shogi_repair_paper.tex](docs/alpha_shogi_repair_paper.tex).
Compile it with `pdflatex docs/alpha_shogi_repair_paper.tex` when LaTeX is
installed.
