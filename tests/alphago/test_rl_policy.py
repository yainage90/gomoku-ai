"""RL 정책 네트워크 자가 대국 및 학습 파이프라인 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import torch

from src.alphago.features import StateEncoder
from src.alphago.train.rl_policy.self_play import evaluate_head_to_head, play_self_play_batch
from src.alphago.train.rl_policy.train import RLTrainConfig, evaluate_rl_checkpoint, train
from src.alphago.train.sl_policy.model import PolicyNetwork


class TestRLPolicyPipeline(unittest.TestCase):
    def _create_dummy_sl_checkpoint(self, path: Path) -> Path:
        encoder = StateEncoder(history_len=4, include_forbidden=False)
        model = PolicyNetwork(
            in_channels=encoder.num_channels,
            channels=16,
            num_blocks=1,
            policy_head_channels=2,
        )
        payload = {
            "epoch": 1,
            "model_config": model.config,
            "encoder_config": {"history_len": 4, "include_forbidden": False},
            "model_state_dict": model.state_dict(),
        }
        torch.save(payload, path)
        return path

    def test_config_from_file(self) -> None:
        cfg = RLTrainConfig.from_file(Path("src/alphago/train/rl_policy/config.yaml"))
        self.assertGreater(cfg.iterations, 0)
        self.assertGreater(cfg.games_per_iter, 0)

    def test_self_play_and_eval(self) -> None:
        encoder = StateEncoder(history_len=4, include_forbidden=False)
        model = PolicyNetwork(in_channels=encoder.num_channels, channels=16, num_blocks=1)
        batch = play_self_play_batch(
            model,
            model,
            encoder,
            num_games=4,
            device=torch.device("cpu"),
            temperature=1.0,
            max_moves=20,
        )
        self.assertEqual(batch.num_games, 4)
        self.assertEqual(batch.wins + batch.losses + batch.draws, 4)
        self.assertGreater(len(batch.actions), 0)
        self.assertEqual(batch.states.shape[0], len(batch.actions))
        self.assertEqual(batch.legal_masks.shape, (len(batch.actions), 225))

        match = evaluate_head_to_head(
            model,
            model,
            encoder,
            num_games=4,
            device=torch.device("cpu"),
            temperature=0.5,
            max_moves=20,
        )
        self.assertEqual(match.num_games, 4)
        self.assertTrue(0.0 <= match.win_rate <= 1.0)

    def test_train_and_resume_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sl_ckpt = self._create_dummy_sl_checkpoint(tmp / "sl_best.pt")
            out_dir = tmp / "rl_out"

            cfg = RLTrainConfig(
                sl_checkpoint=sl_ckpt,
                output_dir=out_dir,
                iterations=2,
                games_per_iter=4,
                mini_batch_size=16,
                pool_add_interval=1,
                eval_interval=1,
                eval_games=4,
                device="cpu",
                amp=False,
                log_interval=1,
            )
            res = train(cfg)
            self.assertTrue(Path(res["best_checkpoint"]).exists())
            self.assertTrue(Path(res["last_checkpoint"]).exists())
            self.assertEqual(len(res["history"]), 2)

            # Resume for 1 more iteration
            cfg_resume = RLTrainConfig(
                sl_checkpoint=sl_ckpt,
                output_dir=out_dir,
                iterations=3,
                games_per_iter=4,
                mini_batch_size=16,
                pool_add_interval=1,
                eval_interval=1,
                eval_games=4,
                device="cpu",
                amp=False,
                log_interval=1,
                resume=out_dir / "last.pt",
            )
            res2 = train(cfg_resume)
            self.assertEqual(len(res2["history"]), 3)

            eval_res = evaluate_rl_checkpoint(
                out_dir / "best.pt",
                sl_ckpt,
                num_games=4,
                device_str="cpu",
                use_amp=False,
            )
            self.assertEqual(eval_res["num_games"], 4)


if __name__ == "__main__":
    unittest.main()
