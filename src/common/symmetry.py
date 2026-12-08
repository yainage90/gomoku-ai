"""15x15 보드의 8방향 Dihedral(D4) 대칭 변환 유틸리티 (AlphaGo-1·AlphaGo Zero 공용)."""

import numpy as np

from src.env.renju import BOARD_SIZE, NUM_CELLS


def apply_dihedral_state(state: np.ndarray, sym_id: int) -> np.ndarray:
    """상태 텐서 `[..., 15, 15]`에 8방향 Dihedral(D4) 대칭 변환(`sym_id` 0..7)을 적용합니다."""
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id는 0..7 범위여야 합니다: {sym_id}")
    k = sym_id % 4
    do_flip = sym_id >= 4
    out = np.rot90(state, k=k, axes=(-2, -1)) if k != 0 else state
    if do_flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def apply_dihedral_policy(pi: np.ndarray, sym_id: int) -> np.ndarray:
    """정책 분포 `[..., 225]`에 상태와 동일한 8방향 Dihedral 대칭 변환(`sym_id` 0..7)을 적용합니다."""
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id는 0..7 범위여야 합니다: {sym_id}")
    orig_shape = pi.shape
    grid = pi.reshape(*orig_shape[:-1], BOARD_SIZE, BOARD_SIZE)
    transformed = apply_dihedral_state(grid, sym_id)
    return np.ascontiguousarray(transformed.reshape(*orig_shape[:-1], NUM_CELLS))


def _build_action_sym_table() -> np.ndarray:
    """`apply_dihedral_policy`와 같은 변환을 착수 인덱스에 적용하는 표 `int64[8, 225]`."""
    eye = np.eye(NUM_CELLS, dtype=np.float32)
    return np.stack([apply_dihedral_policy(eye, s).argmax(axis=1) for s in range(8)]).astype(np.int64)


ACTION_SYM = _build_action_sym_table()
