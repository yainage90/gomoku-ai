"""AlphaGo / AlphaGo Zero ONNX 내보내기 단위 테스트."""

import json
from pathlib import Path
import tempfile
import unittest

import onnx
import torch

from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.value_network.model import ValueNetwork
from src.alphago_zero.model import DualHeadResNet
from src.env.renju import BOARD_SIZE, NUM_CELLS
from src.export_onnx import (
    detect_model_type,
    export_all_checkpoints,
    export_checkpoint_to_onnx,
    main as export_main,
)


def _save_dummy_checkpoints(base_dir: Path) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    zero = DualHeadResNet(
        in_channels=4,
        channels=16,
        num_blocks=1,
        policy_head_channels=4,
        value_head_channels=4,
        value_hidden_dim=16,
    )
    zero_path = base_dir / "alphago_zero_best.pt"
    torch.save(
        {
            "iteration": 12,
            "total_games": 768,
            "model_config": zero.config,
            "encoder_config": {"history_mode": "compact", "history_steps": 8, "include_forbidden": False},
            "model_state_dict": zero.state_dict(),
        },
        zero_path,
    )
    paths["alphago_zero"] = zero_path

    policy = PolicyNetwork(in_channels=9, channels=16, num_blocks=1, policy_head_channels=2)
    policy_path = base_dir / "rl_policy_best.pt"
    torch.save(
        {
            "iteration": 50,
            "best_win_rate": 0.72,
            "model_config": policy.config,
            "encoder_config": {"history_len": 4, "include_forbidden": False},
            "model_state_dict": policy.state_dict(),
        },
        policy_path,
    )
    paths["policy"] = policy_path

    rollout = RolloutPolicyNetwork(in_channels=9, channels=12, num_layers=2)
    rollout_path = base_dir / "roll_policy_best.pt"
    torch.save(
        {
            "epoch": 10,
            "best_val_top1": 0.41,
            "model_config": rollout.config,
            "encoder_config": {"history_len": 4, "include_forbidden": False},
            "model_state_dict": rollout.state_dict(),
        },
        rollout_path,
    )
    paths["rollout"] = rollout_path

    value = ValueNetwork(
        in_channels=9,
        channels=16,
        num_blocks=1,
        value_head_channels=1,
        value_hidden_dim=16,
    )
    value_path = base_dir / "value_network_best.pt"
    torch.save(
        {
            "epoch": 8,
            "best_val_mse": 0.25,
            "model_config": value.config,
            "encoder_config": {"history_len": 4, "include_forbidden": False},
            "model_state_dict": value.state_dict(),
        },
        value_path,
    )
    paths["value"] = value_path

    return paths


class TestExportOnnx(unittest.TestCase):
    def test_detect_and_export_all_architectures_dynamic_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpts = _save_dummy_checkpoints(tmp / "ckpts")
            out_dir = tmp / "onnx"

            expected = {
                "alphago_zero": (4, ["policy_logits", "value"], {"policy_logits": ["batch", NUM_CELLS], "value": ["batch"]}),
                "policy": (9, ["policy_logits"], {"policy_logits": ["batch", NUM_CELLS]}),
                "rollout": (9, ["policy_logits"], {"policy_logits": ["batch", NUM_CELLS]}),
                "value": (9, ["value"], {"value": ["batch"]}),
            }

            for mtype, ckpt_path in ckpts.items():
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self.assertEqual(detect_model_type(ckpt), mtype)

                out_path = out_dir / f"{mtype}.onnx"
                res = export_checkpoint_to_onnx(
                    ckpt_path,
                    out_path,
                    verify=True,
                    write_metadata_json=True,
                )
                in_ch, out_names, expected_out_shapes = expected[mtype]

                self.assertEqual(res.model_type, mtype)
                self.assertEqual(res.in_channels, in_ch)
                self.assertEqual(res.output_names, out_names)
                self.assertTrue(res.verified)
                self.assertTrue(out_path.is_file())
                self.assertIsNotNone(res.metadata_path)
                self.assertTrue(res.metadata_path.is_file())  # type: ignore[union-attr]

                model_proto = onnx.load(str(out_path))
                onnx.checker.check_model(model_proto, full_check=True)

                in_dims = [d.dim_param or d.dim_value for d in model_proto.graph.input[0].type.tensor_type.shape.dim]
                self.assertEqual(in_dims, ["batch", in_ch, BOARD_SIZE, BOARD_SIZE])

                actual_out_shapes = {
                    o.name: [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]
                    for o in model_proto.graph.output
                }
                self.assertEqual(actual_out_shapes, expected_out_shapes)

                props = {p.key: p.value for p in model_proto.metadata_props}
                self.assertEqual(props["model_type"], mtype)
                self.assertEqual(props["in_channels"], str(in_ch))

                meta_json = json.loads(res.metadata_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
                self.assertEqual(meta_json["model_type"], mtype)
                self.assertEqual(meta_json["output_names"], out_names)

    def test_include_probs_and_static_batch_and_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpts = _save_dummy_checkpoints(tmp / "ckpts")

            zero_probs = export_checkpoint_to_onnx(
                ckpts["alphago_zero"],
                tmp / "zero_probs.onnx",
                static_batch=1,
                include_probs=True,
                verify=True,
            )
            self.assertEqual(zero_probs.output_names, ["policy_logits", "value", "policy_probs"])
            proto = onnx.load(str(zero_probs.output_path))
            in_dims = [d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim]
            self.assertEqual(in_dims, [1, 4, BOARD_SIZE, BOARD_SIZE])

            legacy_res = export_checkpoint_to_onnx(
                ckpts["policy"],
                tmp / "policy_legacy.onnx",
                include_probs=True,
                legacy_exporter=True,
                opset_version=18,
                verify=True,
            )
            self.assertEqual(legacy_res.output_names, ["policy_logits", "policy_probs"])
            self.assertTrue(legacy_res.verified)

    def test_export_all_and_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpts = _save_dummy_checkpoints(tmp / "ckpts")
            targets = {
                "zero": (ckpts["alphago_zero"], "alphago_zero"),
                "rl": (ckpts["policy"], "policy"),
                "missing": (tmp / "does_not_exist.pt", "value"),
            }
            results = export_all_checkpoints(tmp / "batch_out", targets=targets, verify=True)  # type: ignore[arg-type]
            self.assertEqual(len(results), 2)
            self.assertTrue((tmp / "batch_out" / "zero.onnx").is_file())
            self.assertTrue((tmp / "batch_out" / "rl.onnx").is_file())

            cli_out = tmp / "cli" / "model.onnx"
            export_main(
                [
                    "--checkpoint",
                    str(ckpts["alphago_zero"]),
                    "--output",
                    str(cli_out),
                    "--metadata-json",
                ]
            )
            self.assertTrue(cli_out.is_file())
            self.assertTrue(cli_out.with_suffix(".metadata.json").is_file())

    def test_invalid_inputs_raise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with self.assertRaises(FileNotFoundError):
                export_checkpoint_to_onnx(tmp / "missing.pt", tmp / "out.onnx")
            with self.assertRaises(ValueError):
                export_checkpoint_to_onnx(tmp / "missing.pt", tmp / "out.onnx", static_batch=0)


if __name__ == "__main__":
    unittest.main()
