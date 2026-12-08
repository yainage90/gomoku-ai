"""전처리된 기보(.npz) 데이터를 SL 정책 학습용 PyTorch Dataset으로 제공합니다.

`dataset/processed`(RenjuNet)와 `dataset/corpus`(RenjuNet + Gomocup) 포맷을 모두 읽습니다.
코퍼스에 `policy_start`가 있으면 대회 지정 오프닝 수(엔진이 고르지 않은 수)는 타깃에서 제외합니다.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.alphago.data.preprocess import load_processed_split
from src.alphago.features import StateEncoder
from src.common.symmetry import ACTION_SYM, apply_dihedral_state


class SLPolicyDataset(Dataset[tuple[torch.Tensor, int]]):
    """전처리된 RenjuNet Ragged Array(.npz)에서 (상태 텐서, 다음 착수) 쌍을 생성하는 Dataset."""

    def __init__(
        self,
        npz_path: str | Path,
        *,
        history_len: int = 4,
        include_forbidden: bool = False,
        min_move_idx: int = 0,
        rated_only: bool = False,
        max_samples: int | None = None,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        data = load_processed_split(npz_path)
        self.moves: np.ndarray = data["moves"]
        self.offsets: np.ndarray = data["offsets"]
        self.encoder = StateEncoder(
            history_len=history_len,
            include_forbidden=include_forbidden,
        )
        self.min_move_idx = min_move_idx
        self.augment = augment
        self.seed = seed
        self._rng: np.random.Generator | None = None

        # 조건(rated_only, min_move_idx)에 맞는 유효 포지션 인덱스 매핑 구성
        num_games = len(self.offsets) - 1
        lengths = np.diff(self.offsets)
        if rated_only and "rated" in data:
            game_mask = data["rated"] == 1
        else:
            game_mask = np.ones(num_games, dtype=bool)

        # 코퍼스의 대회 지정 오프닝 수는 policy 타깃에서 제외
        if "policy_start" in data:
            start_idx = np.maximum(data["policy_start"].astype(np.int64), min_move_idx)
        else:
            start_idx = np.full(num_games, min_move_idx, dtype=np.int64)

        if bool(np.all(start_idx == 0)) and bool(np.all(game_mask)):
            self._pos_indices: np.ndarray | None = None
            total_positions = int(self.offsets[-1])
        else:
            valid_chunks: list[np.ndarray] = []
            for g in np.flatnonzero(game_mask):
                length = int(lengths[g])
                skip = int(start_idx[g])
                if length > skip:
                    start = int(self.offsets[g]) + skip
                    end = int(self.offsets[g + 1])
                    valid_chunks.append(np.arange(start, end, dtype=np.int64))
            if valid_chunks:
                self._pos_indices = np.concatenate(valid_chunks)
            else:
                self._pos_indices = np.empty(0, dtype=np.int64)
            total_positions = len(self._pos_indices)

        if max_samples is not None:
            total_positions = min(total_positions, max_samples)
            if self._pos_indices is not None:
                self._pos_indices = self._pos_indices[:total_positions]

        self._length = total_positions

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        pos = int(self._pos_indices[idx]) if self._pos_indices is not None else idx
        game_idx = int(np.searchsorted(self.offsets, pos, side="right")) - 1
        game_start = int(self.offsets[game_idx])
        game_end = int(self.offsets[game_idx + 1])
        move_idx = pos - game_start

        game_moves = self.moves[game_start:game_end]
        target_action = int(game_moves[move_idx])
        planes = self.encoder.encode_from_moves(game_moves, move_idx)

        if self.augment:
            sym = int(self._get_rng().integers(0, 8))
            if sym:
                planes = apply_dihedral_state(planes, sym)
                target_action = int(ACTION_SYM[sym, target_action])

        return torch.from_numpy(planes), target_action

    def _get_rng(self) -> np.random.Generator:
        """DataLoader 워커마다 다른 난수열을 쓰도록 첫 호출 시 RNG를 만듭니다."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, wid, torch.initial_seed() % (2**31)])
        return self._rng
