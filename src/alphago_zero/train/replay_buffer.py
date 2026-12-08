"""AlphaGo Zero 자가 대국 학습 샘플용 메모리 효율형 원형 리플레이 버퍼.

상태 텐서를 `uint8`로 저장해 메모리 및 디스크 용량을 4배 절감하며,
샘플링 시점에 8방향 Dihedral(D4) 대칭 증강을 적용합니다.
"""

from pathlib import Path

import numpy as np

from src.alphago_zero.features import augment_batch
from src.env.renju import BOARD_SIZE, NUM_CELLS


class ReplayBuffer:
    """고정 용량 원형 리플레이 버퍼 (`(state, pi, z)` 저장 및 디스크 저장/복원 지원)."""

    def __init__(self, capacity: int, num_channels: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity는 1 이상이어야 합니다: {capacity}")
        self.capacity = int(capacity)
        self.num_channels = int(num_channels)

        self.states = np.zeros(
            (self.capacity, self.num_channels, BOARD_SIZE, BOARD_SIZE),
            dtype=np.uint8,
        )
        self.policies = np.zeros((self.capacity, NUM_CELLS), dtype=np.float32)
        self.values = np.zeros((self.capacity,), dtype=np.float32)

        self.size: int = 0
        self.cursor: int = 0

    def __len__(self) -> int:
        return self.size

    def add_samples(
        self,
        states: np.ndarray,
        policies: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """배치 샘플 `(states[N, C, 15, 15], policies[N, 225], values[N])`을 원형 버퍼에 추가합니다."""
        n = len(values)
        if n == 0:
            return
        if states.shape[1:] != (self.num_channels, BOARD_SIZE, BOARD_SIZE):
            raise ValueError(
                f"상태 채널/크기 불일치: expected {(self.num_channels, BOARD_SIZE, BOARD_SIZE)}, "
                f"got {states.shape[1:]}"
            )

        states_u8 = np.asarray(states, dtype=np.uint8)
        policies_f32 = np.asarray(policies, dtype=np.float32)
        values_f32 = np.asarray(values, dtype=np.float32)

        if n >= self.capacity:
            self.states[:] = states_u8[-self.capacity :]
            self.policies[:] = policies_f32[-self.capacity :]
            self.values[:] = values_f32[-self.capacity :]
            self.size = self.capacity
            self.cursor = 0
            return

        end = self.cursor + n
        if end <= self.capacity:
            self.states[self.cursor : end] = states_u8
            self.policies[self.cursor : end] = policies_f32
            self.values[self.cursor : end] = values_f32
        else:
            first = self.capacity - self.cursor
            second = n - first
            self.states[self.cursor :] = states_u8[:first]
            self.policies[self.cursor :] = policies_f32[:first]
            self.values[self.cursor :] = values_f32[:first]

            self.states[:second] = states_u8[first:]
            self.policies[:second] = policies_f32[first:]
            self.values[:second] = values_f32[first:]

        self.cursor = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        augment: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """버퍼에서 `batch_size`만큼 균일 랜덤 샘플링해 `(states_f32, policies_f32, values_f32)`를 반환합니다."""
        if self.size == 0:
            raise ValueError("ReplayBuffer가 비어 있어 샘플링할 수 없습니다.")
        replace = batch_size > self.size
        indices = rng.choice(self.size, size=batch_size, replace=replace)

        states_b = self.states[indices].astype(np.float32, copy=True)
        policies_b = self.policies[indices].copy()
        values_b = self.values[indices].copy()

        if augment:
            states_b, policies_b = augment_batch(states_b, policies_b, rng)

        return states_b, policies_b, values_b

    def save(self, path: str | Path, *, iteration: int | None = None) -> None:
        """현재 버퍼의 유효 샘플을 원자적(.tmp -> replace)으로 압축 `.npz` 파일에 저장합니다."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        payload: dict[str, np.ndarray] = {
            "states": self.states[: self.size],
            "policies": self.policies[: self.size],
            "values": self.values[: self.size],
            "cursor": np.int64(self.cursor),
            "size": np.int64(self.size),
            "num_channels": np.int64(self.num_channels),
        }
        if iteration is not None:
            payload["iteration"] = np.int64(iteration)
        try:
            with tmp_path.open("wb") as f:
                np.savez_compressed(f, **payload)
            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def load(self, path: str | Path) -> int:
        """저장된 `.npz` 파일에서 버퍼 내용을 복원하고 로드된 샘플 수를 반환합니다."""
        in_path = Path(path)
        with np.load(in_path) as data:
            saved_channels = int(data["num_channels"])
            if saved_channels != self.num_channels:
                raise ValueError(
                    f"ReplayBuffer 채널 수 불일치: saved={saved_channels}, current={self.num_channels}"
                )
            states = data["states"]
            policies = data["policies"]
            values = data["values"]
            saved_size = int(data["size"])
            saved_cursor = int(data["cursor"])

        if saved_size == 0:
            self.size = 0
            self.cursor = 0
            return 0

        if saved_size < self.capacity:
            # 가득 찼던 버퍼를 더 큰 용량으로 복원할 때 기존 데이터 덮어쓰기 및 빈 슬롯 노출을 방지하기 위해 선형 재배치
            if saved_cursor != saved_size:
                ordered_idx = (np.arange(saved_size) + saved_cursor) % saved_size
                self.states[:saved_size] = states[ordered_idx]
                self.policies[:saved_size] = policies[ordered_idx]
                self.values[:saved_size] = values[ordered_idx]
            else:
                self.states[:saved_size] = states[:saved_size]
                self.policies[:saved_size] = policies[:saved_size]
                self.values[:saved_size] = values[:saved_size]
            self.size = saved_size
            self.cursor = saved_size
        elif saved_size == self.capacity:
            self.states[:saved_size] = states[:saved_size]
            self.policies[:saved_size] = policies[:saved_size]
            self.values[:saved_size] = values[:saved_size]
            self.size = saved_size
            self.cursor = saved_cursor % self.capacity
        else:
            # 기존 버퍼가 현재 용량보다 크면 가장 최근 capacity개만 유지
            ordered_idx = (np.arange(saved_size) + saved_cursor) % saved_size
            recent_idx = ordered_idx[-self.capacity :]
            self.states[:] = states[recent_idx]
            self.policies[:] = policies[recent_idx]
            self.values[:] = values[recent_idx]
            self.size = self.capacity
            self.cursor = 0

        return self.size
