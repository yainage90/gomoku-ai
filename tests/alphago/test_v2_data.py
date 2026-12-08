"""AlphaGo-1 v2 재학습용 변경 테스트: SL 데이터셋 D4 증강·policy_start, value_valid 필터, 대국 오프닝 샘플링."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.alphago.eval.match import sample_openings, summarize
from src.alphago.features import StateEncoder
from src.alphago.train.sl_policy.dataset import SLPolicyDataset
from src.alphago.train.value_network.dataset import ValueDataset
from src.common.symmetry import ACTION_SYM, apply_dihedral_policy, apply_dihedral_state
from src.env.renju import BOARD_SIZE, NUM_CELLS


def idx(r: int, c: int) -> int:
    return r * BOARD_SIZE + c


GAMES = [
    [idx(7, 7), idx(7, 8), idx(6, 7), idx(6, 8), idx(5, 7), idx(5, 8), idx(3, 2)],
    [idx(7, 7), idx(8, 8), idx(7, 6), idx(8, 7), idx(2, 5), idx(9, 9)],
    [idx(7, 7), idx(6, 6), idx(8, 7), idx(6, 7), idx(9, 7), idx(6, 8), idx(10, 7), idx(1, 1)],
]


def _write_npz(path: Path, *, policy_start: list[int] | None = None, value_valid: list[int] | None = None) -> None:
    offsets = np.zeros(len(GAMES) + 1, dtype=np.int64)
    flat: list[int] = []
    for i, g in enumerate(GAMES):
        flat.extend(g)
        offsets[i + 1] = len(flat)
    extra: dict[str, np.ndarray] = {}
    if policy_start is not None:
        extra["policy_start"] = np.asarray(policy_start, dtype=np.int8)
    if value_valid is not None:
        extra["value_valid"] = np.asarray(value_valid, dtype=np.uint8)
    np.savez_compressed(
        path,
        moves=np.asarray(flat, dtype=np.uint8),
        offsets=offsets,
        results=np.asarray([1, -1, 1], dtype=np.int8),
        **extra,
    )


class TestSymmetry(unittest.TestCase):
    def test_action_sym_matches_policy_transform(self) -> None:
        rng = np.random.default_rng(0)
        for sym in range(8):
            for a in rng.integers(0, NUM_CELLS, size=20):
                onehot = np.zeros(NUM_CELLS, dtype=np.float32)
                onehot[a] = 1.0
                self.assertEqual(int(apply_dihedral_policy(onehot, sym).argmax()), int(ACTION_SYM[sym, a]))


class TestSLDatasetV2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_without_policy_start_unchanged(self) -> None:
        _write_npz(self.dir / "a.npz")
        ds = SLPolicyDataset(self.dir / "a.npz")
        self.assertEqual(len(ds), sum(len(g) for g in GAMES))

    def test_policy_start_skips_opening_moves(self) -> None:
        _write_npz(self.dir / "a.npz", policy_start=[0, 3, 5])
        ds = SLPolicyDataset(self.dir / "a.npz")
        self.assertEqual(len(ds), len(GAMES[0]) + len(GAMES[1]) - 3 + len(GAMES[2]) - 5)
        # 두 번째 판의 첫 타깃은 4번째 수
        _, action = ds[len(GAMES[0])]
        self.assertEqual(action, GAMES[1][3])
        # min_move_idx가 더 크면 그쪽을 따름
        ds2 = SLPolicyDataset(self.dir / "a.npz", min_move_idx=4)
        self.assertEqual(len(ds2), (len(GAMES[0]) - 4) + (len(GAMES[1]) - 4) + (len(GAMES[2]) - 5))

    def test_augment_is_consistent_symmetry(self) -> None:
        """증강 샘플은 원본 (planes, action)에 같은 대칭을 적용한 것 중 하나여야 한다."""
        _write_npz(self.dir / "a.npz")
        plain = SLPolicyDataset(self.dir / "a.npz")
        aug = SLPolicyDataset(self.dir / "a.npz", augment=True, seed=1)
        seen_syms: set[int] = set()
        for i in range(len(plain)):
            p0, a0 = plain[i]
            for _ in range(6):
                p1, a1 = aug[i]
                planes1 = p1.numpy()
                matched = [
                    s
                    for s in range(8)
                    if int(ACTION_SYM[s, a0]) == a1 and np.array_equal(apply_dihedral_state(p0.numpy(), s), planes1)
                ]
                self.assertTrue(matched, f"position {i}: 대칭 불일치")
                seen_syms.update(matched)
                # 타깃 칸은 빈칸(채널 2)이어야 함
                r, c = divmod(a1, BOARD_SIZE)
                self.assertEqual(planes1[2, r, c], 1.0)
        self.assertGreater(len(seen_syms), 4)

    def test_augmented_encoding_equals_encoding_of_transformed_game(self) -> None:
        """착수 좌표를 대칭 변환한 기보를 인코딩한 결과와 같아야 한다 (최근 수 채널 포함)."""
        enc = StateEncoder(history_len=4)
        game = np.asarray(GAMES[2], dtype=np.int64)
        for sym in range(8):
            for k in range(len(game)):
                a = apply_dihedral_state(enc.encode_from_moves(game, k), sym)
                b = enc.encode_from_moves(ACTION_SYM[sym, game], k)
                np.testing.assert_array_equal(a, b)


class TestValueDatasetValueValid(unittest.TestCase):
    def test_value_valid_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.npz"
            _write_npz(path, value_valid=[1, 0, 1])
            ds = ValueDataset(path, augment=False)
            self.assertEqual(ds.num_games, 2)
            _write_npz(path)
            self.assertEqual(ValueDataset(path, augment=False).num_games, 3)


class TestMatchHelpers(unittest.TestCase):
    def test_sample_openings_unique_and_playable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.npz"
            _write_npz(path)
            ops = sample_openings(path, 2, 4, seed=0)
            self.assertEqual(len(ops), 2)
            self.assertTrue(all(len(o) == 4 for o in ops))
            with self.assertRaises(ValueError):
                sample_openings(path, 5, 4, seed=0)

    def test_summarize(self) -> None:
        games = [
            {"black": "A", "white": "B", "winner": "A", "plies": 20},
            {"black": "B", "white": "A", "winner": "B", "plies": 30},
            {"black": "A", "white": "B", "winner": "draw", "plies": 225},
        ]
        s = summarize(games, "A", "B")
        self.assertEqual(s["A_wins"], 1)
        self.assertEqual(s["draws"], 1)
        self.assertAlmostEqual(s["A_score"], 0.5)
        self.assertEqual(s["A_wins_as_black"], 1)


if __name__ == "__main__":
    unittest.main()
