"""Value Network 모델, 데이터셋, 자가 대국 생성 및 학습 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago.features import StateEncoder
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.value_network.dataset import ValueDataset
from src.alphago.train.value_network.generate_data import generate_selfplay_dataset
from src.alphago.train.value_network.model import ValueNetwork
from src.alphago.train.value_network.train import ValueTrainConfig, evaluate_checkpoint, train


class TestValueNetworkPipeline(unittest.TestCase):
    def _create_dummy_npz(self, path: Path) -> None:
        moves = np.array(
            [112, 113, 127, 128, 142, 143, 157, 158, 172]
            + [112, 97, 113, 98, 114, 99, 115, 100, 116, 101],
            dtype=np.uint8,
        )
        offsets = np.array([0, 9, 19], dtype=np.int64)
        results = np.array([1, -1], dtype=np.int8)
        np.savez_compressed(path, moves=moves, offsets=offsets, results=results)

    def _create_dummy_policy_ckpt(self, path: Path) -> Path:
        encoder = StateEncoder(history_len=4, include_forbidden=False)
        model = PolicyNetwork(in_channels=encoder.num_channels, channels=16, num_blocks=1)
        torch.save(
            {
                "epoch": 1,
                "model_config": model.config,
                "encoder_config": {"history_len": 4, "include_forbidden": False},
                "model_state_dict": model.state_dict(),
            },
            path,
        )
        return path

    def test_model_and_trunk_transfer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy_ckpt = self._create_dummy_policy_ckpt(Path(tmpdir) / "policy.pt")
            model = ValueNetwork(in_channels=9, channels=16, num_blocks=1, value_hidden_dim=32)
            loaded = model.load_trunk_from_policy(policy_ckpt)
            self.assertGreater(loaded, 0)

            x = torch.randn(4, 9, 15, 15)
            out = model(x)
            self.assertEqual(out.shape, (4,))
            self.assertTrue(torch.all((out >= -1.0) & (out <= 1.0)))

    def test_config_from_file(self) -> None:
        cfg = ValueTrainConfig.from_file(Path("src/alphago/train/value_network/config.yaml"))
        self.assertGreater(cfg.epochs, 0)

    def test_generate_and_train_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "processed"
            data_dir.mkdir()
            for split in ("train", "val", "test"):
                self._create_dummy_npz(data_dir / f"{split}.npz")

            policy_ckpt = self._create_dummy_policy_ckpt(tmp / "rl_best.pt")
            sp_dir = tmp / "selfplay"
            meta = generate_selfplay_dataset(
                policy_ckpt,
                policy_ckpt,
                sp_dir,
                num_train_games=4,
                num_val_games=2,
                batch_games=4,
                max_sl_opening_moves=4,
                device_str="cpu",
                use_amp=False,
            )
            self.assertEqual(meta["splits"]["train"]["num_games"], 4)
            self.assertEqual(meta["splits"]["val"]["num_games"], 2)

            ds = ValueDataset([data_dir / "train.npz", sp_dir / "train.npz"], positions_per_game=1)
            self.assertEqual(len(ds), 6)
            state, target = ds[0]
            self.assertEqual(state.shape, (9, 15, 15))
            self.assertIn(float(target.item()), (-1.0, 0.0, 1.0))

            out_dir = tmp / "value_ckpt"
            cfg = ValueTrainConfig(
                data_dir=data_dir,
                selfplay_dir=sp_dir,
                output_dir=out_dir,
                init_trunk_checkpoint=policy_ckpt,
                rl_checkpoint=policy_ckpt,
                sl_checkpoint=policy_ckpt,
                auto_generate_selfplay=False,
                channels=16,
                num_blocks=1,
                value_hidden_dim=32,
                epochs=2,
                batch_size=4,
                num_workers=0,
                device="cpu",
                amp=False,
                log_interval=0,
            )
            res = train(cfg)
            self.assertTrue(Path(res["best_checkpoint"]).exists())
            self.assertTrue(Path(res["last_checkpoint"]).exists())
            self.assertIn("test", res)

            ev = evaluate_checkpoint(
                out_dir / "best.pt",
                data_dir / "test.npz",
                batch_size=4,
                num_workers=0,
                device_str="cpu",
                use_amp=False,
            )
            self.assertGreaterEqual(ev["mse"], 0.0)


if __name__ == "__main__":
    unittest.main()
