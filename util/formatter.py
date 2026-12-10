"""Conversions between cshogi moves and the model's flat action space."""

import torch
import cshogi


class Formatter:
    N_FROM = 88
    N_TO = 81
    N_PROMOTION = 2
    N_ACTIONS = N_FROM * N_TO * N_PROMOTION

    @classmethod
    def move_to_index(cls, move: int) -> int:
        """Map a cshogi move ID to the unique model action index."""
        move = int(move) & 0x7FFF  # discard captured-piece metadata
        to_sq = move & 0x7F
        from_sq = (move >> 7) & 0x7F
        promote = (move >> 14) & 1
        if from_sq >= cls.N_FROM or to_sq >= cls.N_TO:
            raise ValueError(f"Move has out-of-range squares: {move}")
        return (from_sq * cls.N_TO + to_sq) * cls.N_PROMOTION + promote

    @classmethod
    def index_to_move(cls, index: int) -> int:
        """Map a flat model action index to a cshogi move ID."""
        if not 0 <= int(index) < cls.N_ACTIONS:
            raise ValueError(f"Action index out of range: {index}")
        from_sq, remainder = divmod(int(index), cls.N_TO * cls.N_PROMOTION)
        to_sq, promote = divmod(remainder, cls.N_PROMOTION)
        return (from_sq << 7) | to_sq | (promote << 14)

    def cordsToInt32(self, from_sq, to_sq, is_promotion):
        """Compatibility helper used by earlier experiments."""
        return (int(from_sq) << 7) | int(to_sq) | (int(bool(is_promotion)) << 14)

    @classmethod
    def legal_action_indices(cls, board: cshogi.Board) -> list[int]:
        return [cls.move_to_index(move) for move in board.legal_moves]

    def mask_tensor(self, logits: torch.Tensor, board: cshogi.Board) -> torch.Tensor:
        """Set illegal action logits to negative infinity, preserving shape."""
        original_shape = logits.shape
        if logits.shape[-1] != self.N_ACTIONS:
            if logits.numel() % self.N_ACTIONS:
                raise ValueError(f"Cannot reshape logits with shape {original_shape}")
            logits = logits.reshape(-1, self.N_ACTIONS)
        else:
            logits = logits.reshape(-1, self.N_ACTIONS)

        legal = self.legal_action_indices(board)
        if not legal:
            raise ValueError("Cannot mask move scores: board has no legal moves")
        legal_mask = torch.zeros(self.N_ACTIONS, dtype=torch.bool, device=logits.device)
        legal_mask[legal] = True
        masked = logits.masked_fill(~legal_mask.unsqueeze(0), -torch.inf)
        return masked.reshape(original_shape)
