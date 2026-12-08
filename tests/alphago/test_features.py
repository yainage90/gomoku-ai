"""AlphaGo 상태 인코더(src/alphago/features.py) 단위 테스트."""

import unittest

import numpy as np

from src.alphago.features import StateEncoder
from src.env.renju import BLACK, BOARD_SIZE, NUM_CELLS, WHITE, RenjuEnv


class TestStateEncoder(unittest.TestCase):
    def test_initial_empty_board(self) -> None:
        encoder = StateEncoder()
        planes = encoder.encode_env(RenjuEnv())

        self.assertEqual(planes.shape, (9, BOARD_SIZE, BOARD_SIZE))
        self.assertEqual(planes.dtype, np.float32)
        np.testing.assert_array_equal(planes[0], 0.0)
        np.testing.assert_array_equal(planes[1], 0.0)
        np.testing.assert_array_equal(planes[2], 1.0)
        np.testing.assert_array_equal(planes[3], 1.0)
        np.testing.assert_array_equal(planes[4], 1.0)
        np.testing.assert_array_equal(planes[5:], 0.0)

    def test_canonical_view_and_history_planes(self) -> None:
        encoder = StateEncoder(history_len=4)
        env = RenjuEnv()
        moves = [
            7 * BOARD_SIZE + 7,  # 흑
            7 * BOARD_SIZE + 8,  # 백
            6 * BOARD_SIZE + 7,  # 흑
            6 * BOARD_SIZE + 8,  # 백
            5 * BOARD_SIZE + 7,  # 흑 -> 백 차례
        ]
        for m in moves:
            env.step(m)

        planes = encoder.encode_env(env)
        self.assertEqual(planes[0].sum(), 2.0)  # 백돌 (내 돌)
        self.assertEqual(planes[1].sum(), 3.0)  # 흑돌 (상대 돌)
        self.assertEqual(planes[2].sum(), NUM_CELLS - 5)
        np.testing.assert_array_equal(planes[3], 0.0)  # 백 차례
        np.testing.assert_array_equal(planes[4], 1.0)

        for i, act in enumerate(reversed(moves[-4:])):
            r, c = divmod(act, BOARD_SIZE)
            self.assertEqual(planes[5 + i].sum(), 1.0)
            self.assertEqual(planes[5 + i, r, c], 1.0)

    def test_encode_from_moves_matches_encode_env(self) -> None:
        encoder = StateEncoder(history_len=4, include_forbidden=True)
        moves = [
            7 * BOARD_SIZE + 7,
            7 * BOARD_SIZE + 8,
            7 * BOARD_SIZE + 6,
            8 * BOARD_SIZE + 8,
            6 * BOARD_SIZE + 7,
            8 * BOARD_SIZE + 9,
            5 * BOARD_SIZE + 7,
        ]
        env = RenjuEnv()
        for step_idx in range(len(moves) + 1):
            np.testing.assert_array_equal(
                encoder.encode_env(env),
                encoder.encode_from_moves(moves, step_idx),
            )
            if step_idx < len(moves):
                env.step(moves[step_idx])

    def test_forbidden_plane_for_black_and_white(self) -> None:
        encoder = StateEncoder(history_len=2, include_forbidden=True)
        self.assertEqual(encoder.num_channels, 8)

        env = RenjuEnv()
        for r, c in [(7, 5), (7, 6), (5, 7), (6, 7)]:
            env.board[r, c] = BLACK

        env.current_player = BLACK
        black_planes = encoder.encode_env(env)
        self.assertEqual(black_planes[-1, 7, 7], 1.0)
        self.assertEqual(black_planes[-1, 0, 0], 0.0)

        env.current_player = WHITE
        white_planes = encoder.encode_env(env)
        np.testing.assert_array_equal(white_planes[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
