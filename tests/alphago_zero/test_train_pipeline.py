"""AlphaGo Zero ReplayBuffer, Self-Play, Arena, 학습 및 재개(resume) E2E 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago_zero.features import ZeroStateEncoder
from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
from src.alphago_zero.model import DualHeadResNet
from src.alphago_zero.train import (
    DEFAULT_CONFIG_PATH,
    ReplayBuffer,
    ZeroTrainConfig,
    evaluate_models_batched,
    run_self_play_games,
    train,
)
from src.alphago_zero.train.arena import evaluate_tactical_suite
from src.env.renju import BLACK, BOARD_SIZE, NUM_CELLS, WHITE


class TestReplayBuffer(unittest.TestCase):
    def test_ring_overwrite_and_save_load(self) -> None:
        buf = ReplayBuffer(capacity=10, num_channels=4)
        states = np.arange(15, dtype=np.uint8)[:, None, None, None]
        states = np.broadcast_to(states, (15, 4, BOARD_SIZE, BOARD_SIZE)).copy()
        policies = np.full((15, NUM_CELLS), 1.0 / NUM_CELLS, dtype=np.float32)
        values = np.linspace(-1.0, 1.0, 15, dtype=np.float32)

        buf.add_samples(states[:6], policies[:6], values[:6])
        self.assertEqual(len(buf), 6)
        buf.add_samples(states[6:], policies[6:], values[6:])
        self.assertEqual(len(buf), 10)

        rng = np.random.default_rng(0)
        sb, pb, vb = buf.sample_batch(8, rng, augment=True)
        self.assertEqual(sb.shape, (8, 4, BOARD_SIZE, BOARD_SIZE))
        self.assertEqual(sb.dtype, np.float32)
        self.assertEqual(pb.shape, (8, NUM_CELLS))
        self.assertEqual(vb.shape, (8,))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "buf.npz"
            buf.save(p)
            buf2 = ReplayBuffer(capacity=10, num_channels=4)
            loaded = buf2.load(p)
            self.assertEqual(loaded, 10)
            np.testing.assert_array_equal(buf2.states[:10], buf.states[:10])
            np.testing.assert_allclose(buf2.values[:10], buf.values[:10])

    def test_load_full_buffer_into_larger_capacity_no_empty_slots(self) -> None:
        """가득 찬 버퍼를 더 큰 용량으로 복원한 뒤 샘플 추가 시 빈 슬롯이나 조기 덮어쓰기가 없어야 함."""
        for add_count in (4, 5):  # 4 -> cursor=1, 5 -> cursor=2 (또는 n>=cap시 cursor=0)
            buf = ReplayBuffer(capacity=3, num_channels=4)
            states = np.arange(1, add_count + 1, dtype=np.uint8)[:, None, None, None]
            states = np.broadcast_to(states, (add_count, 4, BOARD_SIZE, BOARD_SIZE)).copy()
            policies = np.full((add_count, NUM_CELLS), 1.0 / NUM_CELLS, dtype=np.float32)
            values = np.arange(1, add_count + 1, dtype=np.float32)
            for i in range(add_count):
                buf.add_samples(states[i : i + 1], policies[i : i + 1], values[i : i + 1])

            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "full.npz"
                buf.save(p)
                larger = ReplayBuffer(capacity=5, num_channels=4)
                self.assertEqual(larger.load(p), 3)
                self.assertEqual(larger.cursor, 3)

                extra_s = np.full((1, 4, BOARD_SIZE, BOARD_SIZE), 99, dtype=np.uint8)
                extra_p = np.full((1, NUM_CELLS), 1.0 / NUM_CELLS, dtype=np.float32)
                extra_v = np.array([99.0], dtype=np.float32)
                larger.add_samples(extra_s, extra_p, extra_v)

                self.assertEqual(len(larger), 4)
                # 유효 범위 [0, 4) 안에 빈(0) 슬롯이 없고, 기존 3개 샘플이 보존되어야 함
                self.assertTrue(np.all(larger.values[:4] > 0.0))
                self.assertAlmostEqual(float(larger.values[3]), 99.0)


class _PlayerValueMockEvaluator:
    """기권 로직 테스트용: 플레이어별 고정 가치를 반환하는 목 평가기."""

    def __init__(self, black_val: float, white_val: float) -> None:
        self.encoder = ZeroStateEncoder(history_mode="compact")
        self.black_val = float(black_val)
        self.white_val = float(white_val)

    def _eval(self, env, mask: np.ndarray) -> tuple[np.ndarray, float]:
        priors = np.where(mask, 1.0, 0.0).astype(np.float32)
        priors /= float(priors.sum())
        val = self.black_val if env.current_player == BLACK else self.white_val
        return priors, val

    def evaluate_single(self, env, legal_mask: np.ndarray) -> tuple[np.ndarray, float]:
        return self._eval(env, legal_mask)

    def evaluate_batch(self, envs, legal_masks) -> tuple[np.ndarray, np.ndarray]:
        probs = []
        vals = []
        for e, m in zip(envs, legal_masks):
            p, v = self._eval(e, m)
            probs.append(p)
            vals.append(v)
        return np.stack(probs, axis=0), np.asarray(vals, dtype=np.float32)


class TestAlphaGoZeroTrainPipeline(unittest.TestCase):
    def test_config_from_file(self) -> None:
        cfg = ZeroTrainConfig.from_file(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg.history_mode, "compact")
        self.assertEqual(cfg.optimizer, "sgd")
        self.assertEqual(cfg.lr_schedule, "step")
        self.assertEqual(cfg.lr_milestones, sorted(cfg.lr_milestones))
        self.assertEqual(str(cfg.output_dir), "checkpoints/alphago_zero")

    def test_invalid_lr_schedule_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ZeroTrainConfig(lr_schedule="linear")

    def test_self_play_and_arena(self) -> None:
        torch.manual_seed(0)
        enc = ZeroStateEncoder(history_mode="compact")
        m1 = DualHeadResNet(in_channels=enc.num_channels, channels=16, num_blocks=1, value_hidden_dim=16)
        m2 = DualHeadResNet(in_channels=enc.num_channels, channels=16, num_blocks=1, value_hidden_dim=16)
        ev1 = DualHeadEvaluator(m1, enc, device="cpu", amp=False)
        ev2 = DualHeadEvaluator(m2, enc, device="cpu", amp=False)

        sp = run_self_play_games(
            ev1,
            num_games=2,
            batch_games=2,
            num_simulations=4,
            temp_threshold=4,
            seed=42,
        )
        self.assertEqual(sp.num_games, 2)
        self.assertGreater(sp.total_positions, 0)
        self.assertEqual(sp.states.dtype, np.uint8)
        self.assertEqual(sp.states.shape[1:], (4, BOARD_SIZE, BOARD_SIZE))
        np.testing.assert_allclose(sp.policies.sum(axis=-1), np.ones(sp.total_positions), atol=1e-5)

        arena = evaluate_models_batched(
            ev1,
            ev2,
            num_games=2,
            batch_games=2,
            num_simulations=4,
            eval_temp_moves=2,
            seed=42,
        )
        self.assertEqual(arena.total_games, 2)
        self.assertEqual(arena.wins + arena.losses + arena.draws, 2)
        self.assertGreaterEqual(arena.win_rate, 0.0)
        self.assertLessEqual(arena.win_rate, 1.0)

    def test_train_and_resume_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "zero_out"
            cfg = ZeroTrainConfig(
                output_dir=out_dir,
                history_mode="compact",
                channels=16,
                num_blocks=1,
                value_hidden_dim=16,
                iterations=1,
                games_per_iter=2,
                self_play_batch_games=2,
                self_play_sims=4,
                temp_threshold=4,
                buffer_size=1000,
                min_buffer_size=4,
                train_steps_per_iter=2,
                batch_size=8,
                optimizer="adamw",
                eval_interval=1,
                eval_games=2,
                eval_batch_games=2,
                eval_sims=4,
                promote_threshold=0.0,
                device="cpu",
                amp=False,
                seed=7,
                save_buffer_interval=1,
            )
            res1 = train(cfg)
            self.assertEqual(res1["total_games"], 2)
            self.assertTrue((out_dir / "best.pt").exists())
            self.assertTrue((out_dir / "last.pt").exists())
            self.assertTrue((out_dir / "replay_buffer.npz").exists())
            self.assertTrue((out_dir / "history.json").exists())

            # 이어서 학습 (iteration 2) 및 RNG/버퍼/전술/가치 분리 로깅 검증
            ckpt_before = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertIn("rng_state", ckpt_before)
            self.assertIn("tactical", res1["history"][0]["arena"])
            self.assertIn("black", res1["history"][0]["arena"])
            self.assertIn("white", res1["history"][0]["arena"])
            self.assertIn("pair_scores", res1["history"][0]["arena"])
            self.assertIn("decisive_value_loss", res1["history"][0]["train"])
            self.assertIn("draw_mean_abs_pred", res1["history"][0]["train"])
            self.assertIn("draw_pos_ratio", res1["history"][0]["self_play"])

            cfg.iterations = 2
            cfg.resume = out_dir / "last.pt"
            res2 = train(cfg)
            self.assertEqual(res2["total_games"], 4)
            self.assertEqual(len(res2["history"]), 2)
            self.assertIn("tactical", res2["history"][1]["arena"])

            # 옵티마이저(adamw -> sgd) 및 lr 스케줄(cosine -> step) 변경 후 재개
            cfg.iterations = 4
            cfg.optimizer = "sgd"
            cfg.lr = 1e-2
            cfg.weight_decay = 1e-4
            cfg.lr_schedule = "step"
            cfg.lr_milestones = [4]
            cfg.lr_gamma = 0.1
            res3 = train(cfg)
            self.assertEqual(len(res3["history"]), 4)
            self.assertAlmostEqual(res3["history"][2]["lr"], 1e-2)  # iter 3
            self.assertAlmostEqual(res3["history"][3]["lr"], 1e-3)  # iter 4 (milestone)
            ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertIsNone(ckpt["scheduler_state_dict"])
            self.assertEqual(ckpt["train_config"]["optimizer"], "sgd")
            pg = ckpt["optimizer_state_dict"]["param_groups"][0]
            self.assertAlmostEqual(pg["weight_decay"], 1e-4)
            self.assertAlmostEqual(pg["momentum"], 0.9)

            # 같은 sgd/step 설정으로 다시 재개: 옵티마이저 상태가 이어지고 milestone 이후 lr 유지
            cfg.iterations = 5
            cfg.resume = out_dir / "last.pt"
            res4 = train(cfg)
            self.assertAlmostEqual(res4["history"][4]["lr"], 1e-3)

    def test_train_with_parallel_self_play_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "zero_par"
            cfg = ZeroTrainConfig(
                output_dir=out_dir,
                channels=16,
                num_blocks=1,
                value_hidden_dim=16,
                iterations=2,
                games_per_iter=3,
                self_play_workers=2,
                self_play_worker_batch=2,
                self_play_sims=4,
                temp_threshold=4,
                buffer_size=1000,
                min_buffer_size=4,
                train_steps_per_iter=1,
                batch_size=8,
                optimizer="adamw",
                eval_interval=1,
                eval_games=2,
                eval_batch_games=2,
                eval_sims=4,
                promote_threshold=0.0,  # 매 회차 승격 → 워커 가중치 재전송 경로 검증
                device="cpu",
                amp=False,
                seed=11,
            )
            res = train(cfg)
            self.assertEqual(res["total_games"], 6)
            self.assertEqual(res["best_iteration"], 2)
            for rec in res["history"]:
                sp = rec["self_play"]
                self.assertEqual(sp["games"], 3)
                self.assertEqual(sp["black_wins"] + sp["white_wins"] + sp["draws"], 3)
                self.assertGreater(sp["positions"], 0)

    def test_self_play_pool_limited_tactics_prob(self) -> None:
        from src.alphago_zero.train.self_play import SelfPlayPool

        ev = _PlayerValueMockEvaluator(0.0, 0.0)
        all_lim = SelfPlayPool(batch_games=3, num_simulations=4, temp_threshold=4, limited_tactics_prob=1.0)
        sp = all_lim.run(ev, 3, seed=1)
        self.assertEqual(sp.num_games, 3)
        self.assertEqual(sp.limited_games, 3)
        none_lim = SelfPlayPool(batch_games=3, num_simulations=4, temp_threshold=4)
        self.assertEqual(none_lim.run(ev, 3, seed=1).limited_games, 0)

    def test_self_play_resign_tracks_streak_per_player(self) -> None:
        """기권 연속 저평가는 흑/백이 서로 초기화하거나 합산하지 않고 플레이어별로 세야 함."""
        # 매 수 한 번만 탐색해 바로 다음 국면의 고정 가치가 루트에 역전파되게 한다.
        # 1) 흑만 -0.99, 백은 +0.99 -> 백 차례에 흑 카운트가 초기화되지 않고 흑이 기권해야 함
        ev_black_loses = _PlayerValueMockEvaluator(black_val=-0.99, white_val=0.99)
        sp = run_self_play_games(
            ev_black_loses,  # type: ignore[arg-type]
            num_games=2,
            batch_games=2,
            num_simulations=1,
            temp_threshold=4,
            resign_threshold=-0.95,
            resign_consecutive_moves=3,
            resign_disable_prob=0.0,
            seed=42,
        )
        self.assertEqual(sp.resigned_games, 2)
        self.assertEqual(sp.white_wins, 2)

        # 2) 양측 모두 루트 가치가 -0.99일 때(자식 리프 +0.99 역전파)도 합산(12수째)이 아닌
        #    각자 3수째(흑 기준 10, 12, 14수 = 총 14수 둔 시점)에 기권해야 함
        ev_both_low = _PlayerValueMockEvaluator(black_val=0.99, white_val=0.99)
        sp2 = run_self_play_games(
            ev_both_low,  # type: ignore[arg-type]
            num_games=1,
            batch_games=1,
            num_simulations=1,
            temp_threshold=4,
            resign_threshold=-0.95,
            resign_consecutive_moves=3,
            resign_disable_prob=0.0,
            seed=42,
        )
        self.assertEqual(sp2.resigned_games, 1)
        # move_history >= 10(흑 차례: 10, 12, 14 / 백 차례: 11, 13) -> 총 14수 둔 뒤 15수째 흑 차례에 기권
        self.assertEqual(round(sp2.avg_moves), 14)

    def test_tactical_suite_runs(self) -> None:
        torch.manual_seed(0)
        enc = ZeroStateEncoder(history_mode="compact")
        m = DualHeadResNet(in_channels=enc.num_channels, channels=16, num_blocks=1, value_hidden_dim=16)
        ev = DualHeadEvaluator(m, enc, device="cpu", amp=False)
        tac = evaluate_tactical_suite(ev, num_simulations=16, seed=42)
        self.assertEqual(tac["total"], 4)
        self.assertEqual(
            set(tac["cases"]),
            {"immediate_win", "forced_block", "black_four_three", "block_open_three"},
        )
        self.assertEqual(tac["passed"], sum(tac["cases"].values()))
        self.assertEqual(tac["accuracy"], tac["passed"] / tac["total"])


if __name__ == "__main__":
    unittest.main()
