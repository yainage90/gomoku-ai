"""SL 초기화용 (상태, 다음 수, 게임 결과) 데이터셋. 입력 인코딩은 AlphaGo Zero와 동일한 `ZeroStateEncoder`를 사용합니다.

코퍼스 포맷은 `src/alphago/data/corpus.py` 참고.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.alphago.data.corpus import SOURCE_IDS
from src.alphago_zero.features import ZeroStateEncoder, black_forbidden_mask
from src.common.symmetry import ACTION_SYM, apply_dihedral_state
from src.env.renju import BLACK, BOARD_SIZE, NUM_CELLS, WHITE


class ZeroSLDataset(Dataset):
    """코퍼스의 각 국면을 `(planes uint8[C,15,15], action, z, value_mask)`로 반환합니다.

    Args:
        path: 코퍼스 .npz 경로.
        encoder: AlphaGo Zero 상태 인코더 (학습 시 사용할 것과 동일해야 함).
        augment: 샘플마다 랜덤 D4 대칭 적용.
        value_positions_per_game: 판당 평균 value 타깃 국면 수 (상관된 국면 과적합 방지). None이면 전부.
        source_repeat: 출처별 국면 반복 횟수 (예: {"gomocup": 3}).
        gomocup_min_elo_quantile: Gomocup에서 둔 엔진의 Elo가 해당 연도 엔진 Elo 분위수 이상인 수만 policy 타깃으로 사용.
        min_move_idx: 이 수 이전 국면 제외.
    """

    def __init__(
        self,
        path: str | Path,
        encoder: ZeroStateEncoder,
        *,
        augment: bool = False,
        value_positions_per_game: float | None = None,
        source_repeat: dict[str, int] | None = None,
        gomocup_min_elo_quantile: float = 0.0,
        min_move_idx: int = 0,
        max_samples: int | None = None,
        seed: int = 0,
    ) -> None:
        with np.load(path) as d:
            self.moves = d["moves"].astype(np.int64)
            self.offsets = d["offsets"]
            self.results = d["results"].astype(np.int8)
            self.value_valid = d["value_valid"].astype(bool)
            source_ids = d["source_ids"]
            policy_start = d["policy_start"].astype(np.int64)
            years = d["years"]
            black_elo = d["black_elo"].astype(np.int32)
            white_elo = d["white_elo"].astype(np.int32)

        self.encoder = encoder
        self.augment = augment
        self.seed = seed
        lengths = np.diff(self.offsets)
        self.lengths = lengths

        # 판별 value 샘플링 확률
        if value_positions_per_game is None:
            self.value_prob = np.ones(len(lengths), dtype=np.float32)
        else:
            self.value_prob = np.minimum(1.0, value_positions_per_game / np.maximum(lengths, 1)).astype(np.float32)

        # Gomocup 연도별 Elo 기준선
        elo_floor = np.full(len(lengths), -(10**9), dtype=np.int64)
        gid = SOURCE_IDS["gomocup"]
        if gomocup_min_elo_quantile > 0:
            for y in np.unique(years[source_ids == gid]):
                sel = (source_ids == gid) & (years == y)
                elos = np.unique(np.concatenate([black_elo[sel], white_elo[sel]]))
                elos = elos[elos > 0]
                if len(elos):
                    elo_floor[sel] = int(np.quantile(elos, gomocup_min_elo_quantile))

        repeat = np.ones(len(lengths), dtype=np.int64)
        for name, r in (source_repeat or {}).items():
            repeat[source_ids == SOURCE_IDS[name]] = int(r)

        game_idx_parts: list[np.ndarray] = []
        move_idx_parts: list[np.ndarray] = []
        for g in range(len(lengths)):
            start = max(int(policy_start[g]), min_move_idx)
            ks = np.arange(start, int(lengths[g]), dtype=np.int64)
            if source_ids[g] == gid and gomocup_min_elo_quantile > 0:
                mover_elo = np.where(ks % 2 == 0, black_elo[g], white_elo[g])
                ks = ks[(mover_elo >= elo_floor[g]) | (mover_elo == 0)]
            if len(ks) == 0:
                continue
            ks = np.tile(ks, int(repeat[g]))
            game_idx_parts.append(np.full(len(ks), g, dtype=np.int32))
            move_idx_parts.append(ks.astype(np.int16))

        self.game_idx = np.concatenate(game_idx_parts)
        self.move_idx = np.concatenate(move_idx_parts)
        if max_samples is not None and max_samples < len(self.game_idx):
            sel = np.random.default_rng(seed).choice(len(self.game_idx), size=max_samples, replace=False)
            sel.sort()
            self.game_idx = self.game_idx[sel]
            self.move_idx = self.move_idx[sel]
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.game_idx)

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, wid, torch.initial_seed() % (2**31)])
        return self._rng

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, float, float]:
        g = int(self.game_idx[i])
        k = int(self.move_idx[i])
        start = int(self.offsets[g])
        history = self.moves[start : start + k]

        board = np.zeros(NUM_CELLS, dtype=np.int8)
        board[history[0::2]] = BLACK
        board[history[1::2]] = WHITE
        board = board.reshape(BOARD_SIZE, BOARD_SIZE)
        current = BLACK if k % 2 == 0 else WHITE

        planes = self.encoder.encode_state(
            board,
            current,
            history,
            black_forbidden_mask(board) if self.encoder.include_forbidden else None,
            dtype=np.uint8,
        )
        action = int(self.moves[start + k])

        result = int(self.results[g])
        z = float(result if current == BLACK else -result)
        rng = self._get_rng()
        vmask = 1.0 if (self.value_valid[g] and rng.random() < self.value_prob[g]) else 0.0

        if self.augment:
            sym = int(rng.integers(0, 8))
            if sym:
                planes = apply_dihedral_state(planes, sym)
                action = int(ACTION_SYM[sym, action])

        return torch.from_numpy(planes), action, z, vmask
