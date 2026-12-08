"""웹게임 서버 및 대국 세션 API 테스트."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.env.renju import BLACK, BOARD_SIZE, WHITE, RenjuEnv
from src.web.game_session import (
    DEFAULT_SIMULATIONS,
    DEFAULT_ZERO_SIMULATIONS,
    ModelRegistry,
    SessionManager,
    compute_forbidden_points,
    compute_forbidden_reasons,
    find_winning_line,
)
from src.web.server import GomokuWebServer, build_arg_parser
from src.web.tunnel import PublicTunnel, TunnelError, build_tunnel_command, parse_tunnel_url


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestRenjuWebHelpers(unittest.TestCase):
    def test_find_winning_line_black_five(self) -> None:
        env = RenjuEnv()
        # 흑이 (7,3)~(7,7) 5목 완성
        moves = [
            (7, 3), (0, 0),
            (7, 4), (0, 1),
            (7, 5), (0, 2),
            (7, 6), (0, 3),
            (7, 7),
        ]
        for r, c in moves:
            env.step(r * BOARD_SIZE + c)
        self.assertTrue(env.done)
        self.assertEqual(env.winner, BLACK)
        self.assertEqual(
            find_winning_line(env),
            [[7, 3], [7, 4], [7, 5], [7, 6], [7, 7]],
        )

    def test_compute_forbidden_points_detects_double_three(self) -> None:
        env = RenjuEnv()
        # (7,7)을 기준으로 3-3 금수 형태 구성
        env.board[7, 6] = BLACK
        env.board[7, 5] = BLACK
        env.board[6, 7] = BLACK
        env.board[5, 7] = BLACK
        env.current_player = BLACK
        forbidden = compute_forbidden_points(env)
        self.assertIn([7, 7], forbidden)
        reasons = compute_forbidden_reasons(env)
        self.assertEqual(reasons.get("7,7"), "double_three")


class TestGomokuWebServer(unittest.TestCase):
    server: GomokuWebServer
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        registry = ModelRegistry()
        registry.load()
        cls.server = GomokuWebServer(("127.0.0.1", 0), registry=registry)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_static_index_and_health(self) -> None:
        with urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("gomoku-canvas", html)

        status, body = _http_json(f"{self.base_url}/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["simulations"], DEFAULT_SIMULATIONS)
        self.assertEqual(body["zero_simulations"], DEFAULT_ZERO_SIMULATIONS)
        self.assertEqual(DEFAULT_SIMULATIONS, 240)
        self.assertEqual(DEFAULT_ZERO_SIMULATIONS, 640)
        self.assertIn("alphago", body["models"])
        self.assertIn("alphago_zero", body["models"])
        self.assertTrue(body["zero_checkpoint"].endswith("checkpoints/alphago_zero/best.pt"))
        parsed_args = build_arg_parser().parse_args([])
        self.assertEqual(parsed_args.host, "0.0.0.0")
        self.assertTrue(parsed_args.public)
        self.assertEqual(parsed_args.tunnel, "tailscale")
        self.assertEqual(parsed_args.simulations, 240)
        self.assertEqual(parsed_args.zero_simulations, 640)
        self.assertEqual(parsed_args.models, "zero")

        local_only = build_arg_parser().parse_args(["--no-public", "--tunnel", "cloudflared"])
        self.assertFalse(local_only.public)
        self.assertEqual(local_only.tunnel, "cloudflared")

        with urlopen(f"{self.base_url}/res/win.png", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "image/png")
            self.assertGreater(len(resp.read()), 0)

    def test_full_game_flow_human_black_ai_white(self) -> None:
        # 1. 새 대국 생성 (빠른 테스트를 위해 easy=RL Policy로 시작)
        status, game = _http_json(f"{self.base_url}/api/game", "POST", {"difficulty": "easy"})
        self.assertEqual(status, 201)
        sid = game["session_id"]
        self.assertEqual(game["human_color"], "black")
        self.assertEqual(game["ai_color"], "white")
        self.assertEqual(game["current_player"], "black")
        self.assertEqual(game["move_count"], 0)

        # 2. 도전자(흑) H8 착수 -> AI(백) 자동 응수
        status, after = _http_json(
            f"{self.base_url}/api/game/{sid}/move",
            "POST",
            {"row": 7, "col": 7},
        )
        self.assertEqual(status, 200)
        self.assertEqual(after["move_count"], 2)
        self.assertEqual(after["board"][7][7], BLACK)
        self.assertIsNotNone(after["ai_move"])
        ai_r, ai_c = after["ai_move"]["row"], after["ai_move"]["col"]
        self.assertEqual(after["board"][ai_r][ai_c], WHITE)
        self.assertEqual(after["current_player"], "black")

        # 3. 이미 돌이 놓인 자리 착수 거부
        status, err = _http_json(
            f"{self.base_url}/api/game/{sid}/move",
            "POST",
            {"row": 7, "col": 7},
        )
        self.assertEqual(status, 400)
        self.assertIn("error", err)

        # 4. 난이도 변경 (normal = MCTS)
        status, changed = _http_json(
            f"{self.base_url}/api/game/{sid}/difficulty",
            "POST",
            {"difficulty": "normal"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(changed["difficulty"], "normal")

        # 5. 무르기 (2수 복원)
        status, undone = _http_json(f"{self.base_url}/api/game/{sid}/undo", "POST")
        self.assertEqual(status, 200)
        self.assertEqual(undone["move_count"], 0)
        self.assertEqual(undone["board"][7][7], 0)

        # 6. 기권 처리
        status, resigned = _http_json(f"{self.base_url}/api/game/{sid}/resign", "POST")
        self.assertEqual(status, 200)
        self.assertTrue(resigned["done"])
        self.assertEqual(resigned["winner"], "white")
        self.assertEqual(resigned["win_reason"], "resign")

        # 7. 리셋 (백돌 선택 -> AI가 흑으로 첫 수 착수)
        status, reset = _http_json(
            f"{self.base_url}/api/game/{sid}/reset",
            "POST",
            {"difficulty": "easy", "human_color": "white"},
        )
        self.assertEqual(status, 200)
        self.assertFalse(reset["done"])
        self.assertIsNone(reset["winner"])
        self.assertEqual(reset["human_color"], "white")
        self.assertEqual(reset["ai_color"], "black")
        self.assertEqual(reset["move_count"], 1)
        self.assertEqual(reset["current_player"], "white")
        self.assertEqual(reset["last_move"]["color"], "black")

        # 8. 도전자(백) 착수 -> AI(흑) 응수
        ai_open = reset["last_move"]
        target_r = 7 if (ai_open["row"], ai_open["col"]) != (7, 7) else 7
        target_c = 7 if (ai_open["row"], ai_open["col"]) != (7, 7) else 8
        status, after_white = _http_json(
            f"{self.base_url}/api/game/{sid}/move",
            "POST",
            {"row": target_r, "col": target_c},
        )
        self.assertEqual(status, 200)
        self.assertEqual(after_white["move_count"], 3)
        self.assertEqual(after_white["board"][target_r][target_c], WHITE)
        self.assertEqual(after_white["current_player"], "white")

    def test_alphago_zero_model_selection_and_mcts_240(self) -> None:
        # 1. 잘못된 모델명 거부
        status, err = _http_json(
            f"{self.base_url}/api/game",
            "POST",
            {"model": "unknown_model"},
        )
        self.assertEqual(status, 400)
        self.assertIn("error", err)

        # 2. AlphaGo Zero 모델로 새 대국 생성 (normal = MCTS 240회)
        status, game = _http_json(
            f"{self.base_url}/api/game",
            "POST",
            {"model": "alphago_zero", "difficulty": "normal", "human_color": "black"},
        )
        self.assertEqual(status, 201)
        sid = game["session_id"]
        self.assertEqual(game["model"], "alphago_zero")
        self.assertEqual(game["model_label"], "AlphaGo Zero")
        self.assertEqual(game["simulations"], 640)

        # 3. 도전자(흑) 착수 -> AlphaGo Zero MCTS 640회 응수
        status, after_zero = _http_json(
            f"{self.base_url}/api/game/{sid}/move",
            "POST",
            {"row": 7, "col": 7},
        )
        self.assertEqual(status, 200)
        self.assertEqual(after_zero["move_count"], 2)
        self.assertIsNotNone(after_zero["ai_move"])
        self.assertEqual(after_zero["ai_move"]["meta"]["model"], "alphago_zero")
        self.assertEqual(after_zero["ai_move"]["meta"]["simulations"], 640)

        # 4. 리셋으로 AlphaGo 1 모델로 전환 -> MCTS 240회 응수 확인
        status, switched = _http_json(
            f"{self.base_url}/api/game/{sid}/reset",
            "POST",
            {"model": "alphago", "difficulty": "normal", "human_color": "black"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(switched["model"], "alphago")
        self.assertEqual(switched["model_label"], "AlphaGo 1")

        status, after_v1 = _http_json(
            f"{self.base_url}/api/game/{sid}/move",
            "POST",
            {"row": 7, "col": 7},
        )
        self.assertEqual(status, 200)
        self.assertEqual(after_v1["move_count"], 2)
        self.assertEqual(after_v1["ai_move"]["meta"]["model"], "alphago")
        self.assertEqual(after_v1["ai_move"]["meta"]["simulations"], 240)


class TestPublicTunnel(unittest.TestCase):
    def test_zero_only_registry_skips_v1(self) -> None:
        registry = ModelRegistry(models=("alphago_zero",))
        registry.load()
        self.assertEqual(registry.models, ("alphago_zero",))
        self.assertEqual(registry.default_model, "alphago_zero")
        self.assertIsNone(registry._evaluator)  # AlphaGo 1 모델은 로드하지 않음
        self.assertIsNone(registry._policy_player)
        manager = SessionManager(registry)
        session = manager.create(human_color=BLACK)
        self.assertEqual(session.model, "alphago_zero")
        state = session.serialize()
        self.assertEqual([m["key"] for m in state["models"]], ["alphago_zero"])
        self.assertEqual(list(state["simulations_by_model"]), ["alphago_zero"])
        with self.assertRaises(ValueError):
            manager.create(human_color=BLACK, model="alphago")
        with self.assertRaises(ValueError):
            session.set_model("alphago")

    def test_parse_tunnel_urls(self) -> None:
        ts_line = "https://my-host.tail12345.ts.net/"
        self.assertEqual(
            parse_tunnel_url("tailscale", ts_line),
            "https://my-host.tail12345.ts.net",
        )
        self.assertIsNone(parse_tunnel_url("tailscale", "Available on the internet:"))

        cf_line = "2026-12-06 INF |  https://gentle-autumn-gomoku-123.trycloudflare.com  |"
        self.assertEqual(
            parse_tunnel_url("cloudflared", cf_line),
            "https://gentle-autumn-gomoku-123.trycloudflare.com",
        )
        self.assertIsNone(parse_tunnel_url("cloudflared", "no url here"))

        bore_line = "2026-12-06 INFO bore_cli::client: listening at bore.pub:41234"
        self.assertEqual(parse_tunnel_url("bore", bore_line), "http://bore.pub:41234")

    def test_build_tunnel_command(self) -> None:
        self.assertEqual(
            build_tunnel_command(
                "tailscale",
                "/usr/bin/tailscale",
                "http://127.0.0.1:8000",
                tailscale_socket="/tmp/ts.sock",
            ),
            ["/usr/bin/tailscale", "--socket=/tmp/ts.sock", "funnel", "8000"],
        )
        self.assertEqual(
            build_tunnel_command("tailscale", "/usr/bin/tailscale", "http://127.0.0.1:8000"),
            ["/usr/bin/tailscale", "funnel", "8000"],
        )
        self.assertEqual(
            build_tunnel_command("cloudflared", "/usr/bin/cloudflared", "http://127.0.0.1:8000"),
            ["/usr/bin/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
        )
        self.assertEqual(
            build_tunnel_command("bore", "/usr/bin/bore", "http://127.0.0.1:9090"),
            ["/usr/bin/bore", "local", "9090", "--to", "bore.pub"],
        )

    def test_missing_executable_raises_tunnel_error(self) -> None:
        tunnel = PublicTunnel(provider="cloudflared", executable="/nonexistent/cloudflared-bin")
        with self.assertRaises(TunnelError):
            tunnel.start("http://127.0.0.1:8000", timeout=2.0)


if __name__ == "__main__":
    unittest.main()
