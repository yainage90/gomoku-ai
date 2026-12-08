"""기보 코퍼스(렌주 재검증, 대칭 중복 제거, Gomocup psq 파서)와 SL 초기화 데이터셋 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.alphago.data.corpus import (
    RawGame,
    canonical_key,
    dedup_games,
    save_corpus,
    validate_renju_game,
)
from src.alphago.data.sources.gomocup import _result_from_filename, parse_elo_table, parse_psq
from src.alphago_zero.features import ZeroStateEncoder, apply_dihedral_state
from src.alphago_zero.train.sl_dataset import ACTION_SYM, ZeroSLDataset
from src.env.renju import BOARD_SIZE


def idx(r: int, c: int) -> int:
    return r * BOARD_SIZE + c


# 흑이 (7,3)~(7,7) 가로 오목, 백은 (0,*)에 둠
BLACK_FIVE = [idx(7, 3), idx(0, 0), idx(7, 4), idx(0, 2), idx(7, 5), idx(0, 4), idx(7, 6), idx(0, 6), idx(7, 7)]


class TestValidate(unittest.TestCase):
    def test_five_truncates_trailing_moves(self) -> None:
        raw = RawGame("renjunet", BLACK_FIVE + [idx(14, 14)], result=1)
        clean, status = validate_renju_game(raw)
        self.assertEqual(status, "five")
        self.assertEqual(clean.moves, BLACK_FIVE)
        self.assertEqual(clean.result, 1)
        self.assertTrue(clean.value_valid)

    def test_board_result_overrides_record(self) -> None:
        clean, status = validate_renju_game(RawGame("gomocup", BLACK_FIVE, result=-1))
        self.assertEqual(status, "five_mismatch")
        self.assertEqual(clean.result, 1)

    def test_duplicate_move_is_dropped(self) -> None:
        clean, status = validate_renju_game(RawGame("renjunet", BLACK_FIVE[:4] + [BLACK_FIVE[0]], result=1))
        self.assertIsNone(clean)
        self.assertEqual(status, "invalid_move")

    def test_unknown_result_without_five_disables_value(self) -> None:
        clean, status = validate_renju_game(RawGame("gomocup", BLACK_FIVE[:6], result=None))
        self.assertEqual(status, "no_five_unknown")
        self.assertFalse(clean.value_valid)

    def test_black_forbidden_move_truncates_and_white_wins(self) -> None:
        # 흑 (7,7)이 3-3 금수: 가로 (7,5)(7,6) + 세로 (5,7)(6,7)
        moves = [idx(7, 5), idx(0, 0), idx(7, 6), idx(0, 3), idx(5, 7), idx(0, 6), idx(6, 7), idx(0, 9), idx(7, 7)]
        clean, status = validate_renju_game(RawGame("renjunet", moves, result=-1))
        self.assertEqual(status, "forbidden_truncated")
        self.assertEqual(clean.moves, moves[:-1])
        self.assertEqual(clean.result, -1)


class TestDedup(unittest.TestCase):
    def test_symmetric_games_share_key(self) -> None:
        moves = BLACK_FIVE[:6]
        for sym in range(8):
            transformed = [int(ACTION_SYM[sym, m]) for m in moves]
            self.assertEqual(canonical_key(transformed), canonical_key(moves))

    def test_dedup_removes_symmetric_duplicate(self) -> None:
        g1, _ = validate_renju_game(RawGame("renjunet", BLACK_FIVE, result=1))
        g2, _ = validate_renju_game(RawGame("gomocup", [int(ACTION_SYM[5, m]) for m in BLACK_FIVE], result=1))
        out, dup = dedup_games([g1, g2])
        self.assertEqual(len(out), 1)
        self.assertEqual(dup, 1)


class TestGomocupParser(unittest.TestCase):
    PSQ = "Piskvorky 15x15, 11:11, 0\n8,8,0\n9,9,0\n7,9,0\n9,7,1200\n10,10,0\nA.zip\nB.zip\n-1\n1,Renju\n"

    def test_parse_psq(self) -> None:
        moves, opening, engines = parse_psq(self.PSQ)
        self.assertEqual(moves[0], idx(7, 7))  # x=8,y=8 → (row 7, col 7)
        self.assertEqual(moves[3], idx(6, 8))  # x=9,y=7 → (row 6, col 8)
        self.assertEqual(len(moves), 5)
        self.assertEqual(opening, 3)
        self.assertEqual(engines, ["A.zip", "B.zip"])

    def test_non_15x15_rejected(self) -> None:
        self.assertIsNone(parse_psq("Piskvorky 20x20, 11:11, 0\n1,1,0\n"))

    def test_filename_result_and_elo(self) -> None:
        self.assertEqual(_result_from_filename("Renju/0_3_10_1.psq"), 1)
        self.assertEqual(_result_from_filename("Renju/0_3_10_2.psq"), -1)
        self.assertEqual(_result_from_filename("Renju/0_3_10_0.psq"), 0)
        elos = parse_elo_table("1. RAPFI24 2309\n    wins: 1\n2. KATAGOMO21.R 2075\n")
        self.assertEqual(elos, {"RAPFI24": 2309, "KATAGOMO21.R": 2075})


class TestZeroSLDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        g1, _ = validate_renju_game(RawGame("renjunet", BLACK_FIVE, result=1))
        g2, _ = validate_renju_game(
            RawGame("gomocup", BLACK_FIVE, result=1, policy_start=3, black_elo=2000, white_elo=1000)
        )
        self.path = Path(self.tmp.name) / "c.npz"
        save_corpus(self.path, [g1, g2])
        self.encoder = ZeroStateEncoder(include_forbidden=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_samples_and_targets(self) -> None:
        ds = ZeroSLDataset(self.path, self.encoder)
        self.assertEqual(len(ds), 9 + 6)  # gomocup은 오프닝 3수 제외
        planes, action, z, vmask = ds[4]
        self.assertEqual(planes.shape, (5, 15, 15))
        self.assertEqual(action, BLACK_FIVE[4])
        self.assertEqual(z, 1.0)  # 흑 차례, 흑승
        self.assertEqual(vmask, 1.0)
        self.assertEqual(int(planes[0].sum()), 2)  # 흑 돌 2개 (현재 차례)
        _, _, z_white, _ = ds[3]
        self.assertEqual(z_white, -1.0)

    def test_elo_filter_and_repeat(self) -> None:
        ds = ZeroSLDataset(self.path, self.encoder, gomocup_min_elo_quantile=0.9, source_repeat={"gomocup": 2})
        # gomocup 3..8 중 흑(짝수 수번: 4,6,8) 3개만 남고 2배 반복
        self.assertEqual(len(ds), 9 + 3 * 2)

    def test_augment_consistent(self) -> None:
        ds = ZeroSLDataset(self.path, self.encoder)
        planes, action, _, _ = ds[6]
        for sym in range(8):
            p = apply_dihedral_state(planes.numpy(), sym)
            a = int(ACTION_SYM[sym, action])
            # 대칭 후에도 정답 칸은 빈칸이어야 함
            self.assertEqual(p[0].reshape(-1)[a] + p[1].reshape(-1)[a], 0)
        self.assertEqual(int(planes[3].max()), 1 if 6 % 2 == 0 else 0)


if __name__ == "__main__":
    unittest.main()
