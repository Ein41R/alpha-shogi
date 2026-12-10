"""A compact policy network for YaneuraOu PackedSfenValue positions."""

import torch
from torch import nn

from config.modelConfig import alphaShogiConfig
from util.formatter import Formatter


class alphaShogi(nn.Module):
    """Predict a legal Shogi move from the 32 discrete PackedSfen bytes.

    Each action is encoded as ``(from_square * 81 + to_square) * 2 + promote``.
    Source indices 0--80 are board squares; 81--87 are cshogi drop sources.
    """

    def __init__(self, config: alphaShogiConfig | None = None):
        super().__init__()
        self.config = config or alphaShogiConfig()
        width = self.config.n_emb
        self.byte_embedding = nn.Embedding(256, 16)
        self.encoder = nn.Sequential(
            nn.Linear(self.config.n_src * 16, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width, width),
            nn.GELU(),
        )
        # These are logits. Do not apply ReLU or softmax before the legal mask
        # and cross-entropy objective.
        self.policy_head = nn.Linear(width, self.config.n_tgt)
        self.formatter = Formatter()
        self.apply(self._init_weights)

    def forward(self, packed_sfen: torch.Tensor) -> torch.Tensor:
        """Return unnormalized action logits with shape ``(batch, 14256)``."""
        packed_sfen = packed_sfen.to(dtype=torch.long)
        if packed_sfen.ndim != 2 or packed_sfen.shape[1] != self.config.n_src:
            raise ValueError(
                f"Expected packed SFEN with shape (batch, {self.config.n_src}), "
                f"got {tuple(packed_sfen.shape)}"
            )
        features = self.byte_embedding(packed_sfen).flatten(start_dim=1)
        return self.policy_head(self.encoder(features))

    @torch.no_grad()
    def generate(self, packed_sfen: torch.Tensor, board) -> int:
        """Return the highest-scoring legal cshogi move for a single position."""
        self.eval()
        if packed_sfen.ndim == 1:
            packed_sfen = packed_sfen.unsqueeze(0)
        logits = self(packed_sfen)
        masked = self.formatter.mask_tensor(logits, board).flatten(start_dim=1)
        action_index = int(masked.argmax(dim=-1).item())
        return self.formatter.index_to_move(action_index)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
