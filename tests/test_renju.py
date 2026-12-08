"""15x15 렌주 룰 엔진(src/env/renju.py) 단위 테스트."""

import unittest

from src.env.renju import BLACK, BOARD_SIZE, EMPTY, WHITE, RenjuEnv


def place(env: RenjuEnv, coords: list[tuple[int, int]], color: int) -> None:
    """테스트용으로 보드에 돌을 직접 배치합니다."""
    for r, c in coords:
        env.board[r, c] = color


class TestRenjuEnv(unittest.TestCase):
    def test_basic_step_undo_clone(self) -> None:
        env = RenjuEnv()
        done, winner = env.step(7 * BOARD_SIZE + 7)  # h8 (흑)
        self.assertFalse(done)
        self.assertEqual(winner, EMPTY)
        self.assertEqual(env.current_player, WHITE)
        self.assertEqual(env.board[7, 7], BLACK)

        cloned = env.clone()
        cloned.step(7 * BOARD_SIZE + 8)
        self.assertEqual(env.board[7, 8], EMPTY)  # 원본 보드는 변하지 않아야 함

        undone = env.undo()
        self.assertEqual(undone, 7 * BOARD_SIZE + 7)
        self.assertEqual(env.board[7, 7], EMPTY)
        self.assertEqual(env.current_player, BLACK)

    def test_black_exact_five_wins(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 3), (7, 4), (7, 5), (7, 6)], BLACK)
        env.current_player = BLACK
        done, winner = env.step(7 * BOARD_SIZE + 7)
        self.assertTrue(done)
        self.assertEqual(winner, BLACK)

    def test_white_overline_wins(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)], WHITE)
        env.current_player = WHITE
        # 백은 (7, 5)에 6목을 만들어도 합법이며 즉시 승리
        done, winner = env.step(7 * BOARD_SIZE + 5)
        self.assertTrue(done)
        self.assertEqual(winner, WHITE)

    def test_black_overline_forbidden(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)], BLACK)
        self.assertTrue(env.is_forbidden(7, 5))
        with self.assertRaises(ValueError):
            env.step(7 * BOARD_SIZE + 5)

    def test_black_double_four_cross_forbidden(self) -> None:
        env = RenjuEnv()
        # 가로 3 + 세로 3이 (7, 7)에서 교차 -> 4-4 금수
        place(env, [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], BLACK)
        self.assertTrue(env.is_forbidden(7, 7))

    def test_black_double_four_same_line_forbidden(self) -> None:
        env = RenjuEnv()
        # 7행: X _ X [X] X _ X (열 3, 5, 7, 9에 흑돌)
        # (7, 6)에 착수하면 열 4와 열 8 각각에서 5목이 완성되는 한 직선 위 4-4 금수
        place(env, [(7, 3), (7, 5), (7, 7), (7, 9)], BLACK)
        self.assertTrue(env.is_forbidden(7, 6))

    def test_black_single_open_four_allowed(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 4), (7, 5), (7, 6)], BLACK)
        self.assertFalse(env.is_forbidden(7, 7))

    def test_black_double_three_simple_forbidden(self) -> None:
        env = RenjuEnv()
        # 가로 (7, 5)-(7, 6) + 세로 (5, 7)-(6, 7) -> (7, 7)은 3-3 금수
        place(env, [(7, 5), (7, 6), (5, 7), (6, 7)], BLACK)
        self.assertTrue(env.is_forbidden(7, 7))

    def test_black_double_three_broken_forbidden(self) -> None:
        env = RenjuEnv()
        # 가로 띄어진 3: (7, 4), (7, 6) + 세로 띄어진 3: (4, 7), (6, 7) -> (7, 7)은 3-3 금수
        place(env, [(7, 4), (7, 6), (4, 7), (6, 7)], BLACK)
        self.assertTrue(env.is_forbidden(7, 7))

    def test_black_four_three_allowed(self) -> None:
        env = RenjuEnv()
        # 가로 4 + 세로 열린 3 -> 4-3은 합법수
        place(env, [(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], BLACK)
        self.assertFalse(env.is_forbidden(7, 7))

    def test_black_exact_five_overrides_forbidden(self) -> None:
        env = RenjuEnv()
        # (7, 7)에서 가로 정확히 5목과 동시에 세로/대각선 4-4가 생기더라도 5목 승리가 우선
        place(
            env,
            [
                (7, 3), (7, 4), (7, 5), (7, 6),  # 가로 5목 완성
                (4, 7), (5, 7), (6, 7),          # 세로 4목
                (4, 4), (5, 5), (6, 6),          # 대각선 4목 (4-4 형태)
            ],
            BLACK,
        )
        self.assertFalse(env.is_forbidden(7, 7))
        done, winner = env.step(7 * BOARD_SIZE + 7)
        self.assertTrue(done)
        self.assertEqual(winner, BLACK)

    def test_blocked_three_not_double_three(self) -> None:
        env = RenjuEnv()
        # 세로 방향 한쪽이 백돌(4, 7)로 막혀 있으므로 열린 3은 가로 1개뿐 -> 3-3 아님
        place(env, [(7, 5), (7, 6), (5, 7), (6, 7)], BLACK)
        place(env, [(4, 7)], WHITE)
        self.assertFalse(env.is_forbidden(7, 7))

    def test_false_double_three_due_to_recursive_overline(self) -> None:
        """재귀 금수(거짓 3-3) 테스트:
        (7, 7)에서 세로는 열린 3이고, 가로는 (7, 5)로 연장해야만 열린 4가 되는 띄어진 3이지만,
        (7, 5) 자체가 세로 장목 금수이므로 가로 3은 유효한 활삼이 아님 -> (7, 7)은 3-3이 아님.
        """
        env = RenjuEnv()
        # 세로 열린 3 (7열)
        place(env, [(5, 7), (6, 7)], BLACK)
        # 가로 띄어진 3 (7행): 유일한 열린 4 연장점은 (7, 5)
        place(env, [(7, 4), (7, 6)], BLACK)
        # (7, 5)를 세로 6목(장목) 금수 자리로 구성
        place(env, [(4, 5), (5, 5), (6, 5), (8, 5), (9, 5)], BLACK)

        self.assertTrue(env.is_forbidden(7, 5))
        self.assertFalse(env.is_forbidden(7, 7))

    def test_false_double_three_when_only_extension_makes_five(self) -> None:
        """연장점이 동시에 5목을 완성하는 경우 활삼에서 제외되어야 함 (리뷰 재현 국면 h8)."""
        from src.common.coords import coord_to_action

        env = RenjuEnv()
        for move in "i8 a1 k8 c1 h7 e1 h9 g1 j4 i1 j5 k1 j6 m1 j7 o1".split():
            env.step(coord_to_action(move))

        h8 = coord_to_action("h8")
        r, c = divmod(h8, BOARD_SIZE)
        self.assertIsNone(env.get_forbidden_reason(r, c))
        self.assertFalse(env.is_forbidden(r, c))
        self.assertTrue(env.get_legal_mask()[h8])
        done, winner = env.step(h8)
        self.assertFalse(done)
        self.assertEqual(winner, EMPTY)

    def test_double_three_still_forbidden_if_other_extension_valid(self) -> None:
        """한쪽 연장점이 5목을 완성해도 반대쪽 연장점이 정상 활사를 만들면 여전히 3-3 금수."""
        env = RenjuEnv()
        # 세로 열린 3: (5, 7), (6, 7) -> (7, 7)
        place(env, [(5, 7), (6, 7)], BLACK)
        # 가로 연속 3: (7, 8), (7, 9) -> (7, 7) 착수 시 (7, 6) 또는 (7, 10)으로 열린 4 가능
        place(env, [(7, 8), (7, 9)], BLACK)
        # (7, 10)이 세로 5목 완성 지점이더라도, (7, 6)이 정상 열린 4 연장점이므로 가로는 유효한 활삼
        place(env, [(3, 10), (4, 10), (5, 10), (6, 10)], BLACK)

        self.assertEqual(env.get_forbidden_reason(7, 7), "double_three")
        self.assertTrue(env.is_forbidden(7, 7))

    def test_find_winning_moves_respects_black_overline(self) -> None:
        """find_winning_moves가 흑의 장목(6목)을 즉승에서 제외하고 정확히 5목만 찾는지 검증."""
        env = RenjuEnv()
        # 7행: (7,2)-(7,4), (7,6)-(7,7) -> (7,5)는 흑 6목(장목)이므로 즉승이 아님
        place(env, [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)], BLACK)
        self.assertEqual(env.find_winning_moves(BLACK), [])

        # 백에게 5목 이상(장목 포함)은 즉승으로 인정
        env2 = RenjuEnv()
        place(env2, [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)], WHITE)
        self.assertEqual(env2.find_winning_moves(WHITE), [7 * BOARD_SIZE + 5])

    def test_fast_c_extension_matches_pure_python_on_random_boards(self) -> None:
        """C 가속 경로와 순수 파이썬 구현의 금수 사유/합법수 마스크/즉승수가 100% 일치해야 함."""
        import numpy as np

        rng = np.random.default_rng(2026)
        env = RenjuEnv()
        for _ in range(300):
            env.reset()
            n_moves = int(rng.integers(6, 70))
            for _m in range(n_moves):
                empty = np.flatnonzero(env.board.reshape(-1) == EMPTY)
                if len(empty) == 0:
                    break
                act = int(rng.choice(empty))
                r, c = divmod(act, BOARD_SIZE)
                env.board[r, c] = BLACK if rng.random() < 0.55 else WHITE
            env.current_player = BLACK if rng.random() < 0.7 else WHITE

            np.testing.assert_array_equal(env.get_legal_mask(), env._get_legal_mask_py())
            self.assertEqual(env.find_winning_moves(BLACK), env._find_winning_moves_py(BLACK))
            self.assertEqual(env.find_winning_moves(WHITE), env._find_winning_moves_py(WHITE))

        # 밀집 보드에서 모든 빈칸의 get_forbidden_reason 일치 검증
        for _ in range(40):
            env.reset()
            indices = rng.choice(BOARD_SIZE * BOARD_SIZE, size=45, replace=False)
            for idx in indices:
                r, c = divmod(int(idx), BOARD_SIZE)
                env.board[r, c] = BLACK if rng.random() < 0.65 else WHITE
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    self.assertEqual(env.get_forbidden_reason(r, c), env._get_forbidden_reason_py(r, c))

    def test_white_double_three_and_double_four_allowed(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 5), (7, 6), (5, 7), (6, 7)], WHITE)
        env.current_player = WHITE
        self.assertTrue(env.is_legal(7 * BOARD_SIZE + 7))

    def test_get_forbidden_reason(self) -> None:
        env = RenjuEnv()
        # 3-3
        place(env, [(7, 5), (7, 6), (5, 7), (6, 7)], BLACK)
        self.assertEqual(env.get_forbidden_reason(7, 7), "double_three")
        self.assertIsNone(env.get_forbidden_reason(0, 0))

        # 4-4
        env.reset()
        place(env, [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], BLACK)
        self.assertEqual(env.get_forbidden_reason(7, 7), "double_four")

        # 장목 (6목 이상)
        env.reset()
        place(env, [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)], BLACK)
        self.assertEqual(env.get_forbidden_reason(7, 5), "overline")

    def test_legal_mask_excludes_forbidden_for_black(self) -> None:
        env = RenjuEnv()
        place(env, [(7, 5), (7, 6), (5, 7), (6, 7)], BLACK)
        env.current_player = BLACK
        mask = env.get_legal_mask()
        self.assertFalse(mask[7 * BOARD_SIZE + 7])
        self.assertTrue(mask[0])


if __name__ == "__main__":
    unittest.main()
