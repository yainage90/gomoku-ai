"""Value Network 학습용 PyTorch Dataset.

RenjuNet 기보(.npz)와 RL 자가 대국(.npz)을 통합 로드하며,
AlphaGo 방식에 따라 게임당 1국면(또는 소수 국면)을 랜덤 샘플링하고
8방향 대칭(회전/반전) 증강을 적용해 국면 간 상관관계로 인한 과적합을 방지합니다.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.alphago.data.preprocess import load_processed_split
from src.alphago.features import StateEncoder
from src.common.symmetry import apply_dihedral_state
from src.env.renju import BLACK, WHITE


_apply_dihedral_augment = apply_dihedral_state


class ValueDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """하나 이상의 Ragged Array `.npz` 파일에서 `(상태 텐서, 현재 플레이어 기준 승패 z)`를 생성합니다."""

    def __init__(
        self,
        npz_paths: str | Path | list[str | Path],
        *,
        history_len: int = 4,
        include_forbidden: bool = False,
        min_move_idx: int = 4,
        positions_per_game: int = 1,
        random_position: bool = True,
        augment: bool = True,
        include_draws: bool = True,
        max_games: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if isinstance(npz_paths, (str, Path)):
            paths = [Path(npz_paths)]
        else:
            paths = [Path(p) for p in npz_paths]

        self.encoder = StateEncoder(
            history_len=history_len,
            include_forbidden=include_forbidden,
        )
        self.min_move_idx = min_move_idx
        self.positions_per_game = max(1, positions_per_game)
        self.random_position = random_position
        self.augment = augment

        moves_list: list[np.ndarray] = []
        offsets_list: list[np.ndarray] = []
        results_list: list[np.ndarray] = []

        cursor = 0
        for p in paths:
            data = load_processed_split(p)
            m = data["moves"]
            o = data["offsets"]
            r = data["results"]

            lengths = np.diff(o)
            valid = lengths > min_move_idx
            if not include_draws:
                valid &= r != 0
            # 코퍼스: 결과를 판 위에서 확정할 수 없는 판은 value 타깃에서 제외
            if "value_valid" in data:
                valid &= data["value_valid"].astype(bool)

            valid_idx = np.flatnonzero(valid)
            for gi in valid_idx:
                start = int(o[gi])
                end = int(o[gi + 1])
                seg = m[start:end]
                moves_list.append(seg)
                offsets_list.append(np.array([cursor, cursor + len(seg)], dtype=np.int64))
                results_list.append(r[gi : gi + 1])
                cursor += len(seg)

        if moves_list:
            self.moves = np.concatenate(moves_list).astype(np.uint8, copy=False)
            starts = np.array([x[0] for x in offsets_list], dtype=np.int64)
            ends = np.array([x[1] for x in offsets_list], dtype=np.int64)
            self.starts = starts
            self.ends = ends
            self.results = np.concatenate(results_list).astype(np.int8, copy=False)
        else:
            self.moves = np.empty(0, dtype=np.uint8)
            self.starts = np.empty(0, dtype=np.int64)
            self.ends = np.empty(0, dtype=np.int64)
            self.results = np.empty(0, dtype=np.int8)

        if max_games is not None and len(self.results) > max_games:
            self.starts = self.starts[:max_games]
            self.ends = self.ends[:max_games]
            self.results = self.results[:max_games]

        self.num_games = len(self.results)

        # 결정적 검증/테스트를 위해 고정 move_idx 미리 생성
        self._fixed_move_indices: np.ndarray | None = None
        if not self.random_position and self.num_games > 0:
            rng = np.random.default_rng(seed)
            fixed = np.empty(self.num_games * self.positions_per_game, dtype=np.int32)
            for gi in range(self.num_games):
                length = int(self.ends[gi] - self.starts[gi])
                low = min(self.min_move_idx, length - 1)
                for k in range(self.positions_per_game):
                    fixed[gi * self.positions_per_game + k] = int(rng.integers(low, length))
            self._fixed_move_indices = fixed

    def __len__(self) -> int:
        return self.num_games * self.positions_per_game

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        game_idx = idx // self.positions_per_game
        start = int(self.starts[game_idx])
        end = int(self.ends[game_idx])
        game_moves = self.moves[start:end]
        length = len(game_moves)

        if self._fixed_move_indices is not None:
            move_idx = int(self._fixed_move_indices[idx])
        else:
            low = min(self.min_move_idx, length - 1)
            move_idx = int(np.random.randint(low, length))

        planes = self.encoder.encode_from_moves(game_moves, move_idx)
        if self.augment:
            sym_id = int(np.random.randint(0, 8))
            planes = _apply_dihedral_augment(planes, sym_id)

        # 현재 차례 플레이어 시점의 승패 타깃 z in {-1.0, 0.0, +1.0}
        current_player = BLACK if (move_idx % 2 == 0) else WHITE
        black_result = int(self.results[game_idx])
        if black_result == 0:
            target = 0.0
        else:
            target = 1.0 if black_result == current_player else -1.0

        return torch.from_numpy(planes), torch.tensor(target, dtype=torch.float32)
