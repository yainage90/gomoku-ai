"""AlphaGo MCTS 15x15 오목(렌주) 웹게임 서버.

실행 예시:
    uv run python -m src.web.server                      # Tailscale Funnel 외부 공개 (기본)
    uv run python -m src.web.server --tunnel cloudflared # Cloudflare Quick Tunnel 사용
    uv run python -m src.web.server --no-public          # 로컬/LAN 전용 실행
    uv run python -m src.web.server --host 0.0.0.0 --port 8080
    uv run python -m src.web.server --models all         # AlphaGo 1도 함께 제공 (기본: Zero만)
    uv run python -m src.web.server --models alphago --config src/alphago/mcts/config_v2.yaml \
        --rl-policy checkpoints/alphago_v2/rl_policy/best.pt --simulations 320   # AlphaGo v2만
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import signal
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.alphago.mcts import DEFAULT_MCTS_CONFIG_PATH
from src.alphago_zero.mcts import DEFAULT_ZERO_MCTS_CONFIG_PATH
from src.env.renju import BLACK, WHITE
from src.web.game_session import (
    DEFAULT_DIFFICULTY,
    DEFAULT_SIMULATIONS,
    DEFAULT_ZERO_SIMULATIONS,
    ModelRegistry,
    SessionManager,
)
from src.web.tunnel import PublicTunnel, TunnelError

STATIC_DIR = Path(__file__).resolve().parent / "static"
RES_DIR = Path(__file__).resolve().parent / "res"


class GomokuWebServer(ThreadingHTTPServer):
    """모델 레지스트리와 세션 매니저를 보유하는 멀티스레드 HTTP 서버."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        registry: ModelRegistry,
        static_dir: Path = STATIC_DIR,
        res_dir: Path = RES_DIR,
    ) -> None:
        self.registry = registry
        self.sessions = SessionManager(registry)
        self.static_dir = static_dir.resolve()
        self.res_dir = res_dir.resolve()
        super().__init__(server_address, GomokuRequestHandler)


class GomokuRequestHandler(BaseHTTPRequestHandler):
    server: GomokuWebServer  # type: ignore[assignment]

    def _client_ip(self) -> str:
        headers = getattr(self, "headers", None)
        if headers is not None:
            cf_ip = headers.get("CF-Connecting-IP")
            if cf_ip:
                return cf_ip.strip()
            forwarded = headers.get("X-Forwarded-For")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return self.address_string()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # 깔끔한 서버 로그 형식 (터널/리버스 프록시 환경에서는 실제 클라이언트 IP 표시)
        print(f"[WEB] {self._client_ip()} - {format % args}")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_str = self.headers.get("Content-Length", "0")
        try:
            length = int(length_str)
        except ValueError as exc:
            raise ValueError("잘못된 Content-Length 헤더입니다.") from exc
        if length <= 0:
            return {}
        if length > 1024 * 64:
            raise ValueError("요청 본문이 너무 큽니다.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("유효한 JSON 형식이 아닙니다.") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON 객체가 필요합니다.")
        return data

    def _serve_file(self, base_dir: Path, rel_path: str) -> None:
        clean = rel_path.lstrip("/")
        if not clean:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        target = (base_dir / clean).resolve()
        try:
            target.relative_to(base_dir)
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript")):
            content_type += "; charset=utf-8"

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        self._serve_file(self.server.static_dir, clean)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": self.server.registry.default_model,
                    "models": list(self.server.registry.models),
                    "zero_checkpoint": str(self.server.registry.zero_config.checkpoint),
                    "device": str(self.server.registry.config.device),
                    "simulations": self.server.registry.simulations,
                    "zero_simulations": self.server.registry.zero_simulations,
                },
            )
            return

        if path.startswith("/api/game/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                sid = parts[2]
                session = self.server.sessions.get(sid)
                if session is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "세션을 찾을 수 없습니다."})
                    return
                self._send_json(HTTPStatus.OK, session.serialize())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "지원하지 않는 API 경로입니다."})
            return

        if path.startswith("/res/"):
            self._serve_file(self.server.res_dir, path.removeprefix("/res/"))
            return

        if path == "/" or path == "":
            self._serve_static("index.html")
            return

        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            # POST /api/game -> 새 대국 세션 생성
            if path == "/api/game":
                difficulty = str(body.get("difficulty", DEFAULT_DIFFICULTY))
                model = str(body.get("model", self.server.registry.default_model))
                color_str = str(body.get("human_color", "black")).lower()
                if color_str not in {"black", "white"}:
                    raise ValueError("human_color는 'black' 또는 'white'여야 합니다.")
                human_color = BLACK if color_str == "black" else WHITE
                session = self.server.sessions.create(
                    difficulty=difficulty,
                    human_color=human_color,
                    model=model,
                )
                self._send_json(HTTPStatus.CREATED, session.serialize())
                return

            parts = path.strip("/").split("/")
            # POST /api/game/{sid}/{action}
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "game":
                sid, action = parts[2], parts[3]
                session = self.server.sessions.get(sid)
                if session is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "세션을 찾을 수 없습니다."})
                    return

                if action == "move":
                    if "row" not in body or "col" not in body:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "row, col 좌표가 필요합니다."},
                        )
                        return
                    row = int(body["row"])
                    col = int(body["col"])
                    state = session.play_human_move(row, col)
                    self._send_json(HTTPStatus.OK, state)
                    return

                if action == "undo":
                    self._send_json(HTTPStatus.OK, session.undo())
                    return

                if action == "resign":
                    self._send_json(HTTPStatus.OK, session.resign())
                    return

                if action == "hint":
                    self._send_json(HTTPStatus.OK, session.hint())
                    return

                if action == "reset":
                    diff = body.get("difficulty")
                    model_raw = body.get("model")
                    color_raw = body.get("human_color")
                    human_color = None
                    if color_raw is not None:
                        color_str = str(color_raw).lower()
                        if color_str not in {"black", "white"}:
                            raise ValueError("human_color는 'black' 또는 'white'여야 합니다.")
                        human_color = BLACK if color_str == "black" else WHITE
                    state = session.reset(
                        difficulty=str(diff) if diff is not None else None,
                        human_color=human_color,
                        model=str(model_raw) if model_raw is not None else None,
                    )
                    self._send_json(HTTPStatus.OK, state)
                    return

                if action == "difficulty":
                    if "difficulty" not in body:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "difficulty 값이 필요합니다."},
                        )
                        return
                    with session.lock:
                        session.set_difficulty(str(body["difficulty"]))
                        state = session.serialize()
                    self._send_json(HTTPStatus.OK, state)
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "지원하지 않는 API 경로입니다."})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"서버 내부 오류: {exc}"},
            )


def _detect_lan_ip() -> str | None:
    """같은 네트워크(LAN)에서 접속 가능한 로컬 IPv4 주소를 감지합니다."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None
    finally:
        sock.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AlphaGo / AlphaGo Zero MCTS 15x15 오목 웹게임 서버")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="바인딩 호스트 (기본: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="서버 포트 (기본: 8000)")
    parser.add_argument(
        "--public",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="외부 공개 터널 자동 실행 여부 (기본: --public, 로컬 전용은 --no-public)",
    )
    parser.add_argument(
        "--tunnel",
        choices=("tailscale", "cloudflared", "bore"),
        default="tailscale",
        help="외부 공개 터널 백엔드 (기본: tailscale)",
    )
    parser.add_argument(
        "--tunnel-timeout",
        type=float,
        default=25.0,
        help="외부 공개 URL 발급 대기 시간(초) (기본: 25)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MCTS_CONFIG_PATH,
        help="AlphaGo 1 MCTS YAML 설정 파일 경로",
    )
    parser.add_argument(
        "--zero-config",
        type=Path,
        default=DEFAULT_ZERO_MCTS_CONFIG_PATH,
        help="AlphaGo Zero MCTS YAML 설정 파일 경로",
    )
    parser.add_argument(
        "--zero-checkpoint",
        type=Path,
        default=None,
        help="AlphaGo Zero 체크포인트 경로 오버라이드 (기본: checkpoints/alphago_zero/best.pt)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help=f"AlphaGo 1 MCTS 탐색 횟수 (기본: {DEFAULT_SIMULATIONS})",
    )
    parser.add_argument(
        "--zero-simulations",
        type=int,
        default=DEFAULT_ZERO_SIMULATIONS,
        help=f"AlphaGo Zero MCTS 탐색 횟수 (기본: {DEFAULT_ZERO_SIMULATIONS})",
    )
    parser.add_argument(
        "--models",
        choices=("zero", "alphago", "all"),
        default="zero",
        help="제공할 AI 모델 (zero: AlphaGo Zero만 [기본], alphago: AlphaGo 1만, all: AlphaGo 1 + Zero)",
    )
    parser.add_argument(
        "--rl-policy",
        type=Path,
        default=Path("checkpoints/alphago/rl_policy/best.pt"),
        help="AlphaGo 1 '입문' 난이도(정책망 단독)에 쓸 RL 정책 체크포인트 (없으면 config의 policy_checkpoint)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    models = {
        "zero": ("alphago_zero",),
        "alphago": ("alphago",),
        "all": ("alphago", "alphago_zero"),
    }[args.models]
    print(
        "학습된 오목 AI 모델 로드 중 ("
        + {"zero": "AlphaGo Zero best", "alphago": "AlphaGo 1", "all": "AlphaGo 1 + AlphaGo Zero best"}[args.models]
        + ")..."
    )
    registry = ModelRegistry(
        models=models,
        config_path=args.config,
        zero_config_path=args.zero_config,
        zero_checkpoint=args.zero_checkpoint,
        simulations=args.simulations,
        zero_simulations=args.zero_simulations,
        rl_policy_ckpt=args.rl_policy,
    )
    registry.load()

    server = GomokuWebServer((args.host, args.port), registry=registry)
    actual_port = server.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}"

    zero_desc = f"AlphaGo Zero({registry.zero_config.checkpoint}, MCTS {args.zero_simulations}회)"
    alphago_desc = f"AlphaGo 1({args.config}, MCTS {args.simulations}회)"
    if registry.models == ("alphago",):
        print(f"모델 로드 완료! {alphago_desc}")
    elif "alphago" in registry.models:
        print(f"모델 로드 완료! {alphago_desc} & {zero_desc}")
    else:
        print(f"모델 로드 완료! {zero_desc}")

    # SIGTERM으로 종료해도 Ctrl+C와 같이 터널(tailscale 등)을 정리하도록 함
    def _on_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    tunnel: PublicTunnel | None = None
    public_url: str | None = None
    if args.public:
        print(f"외부 공개 터널({args.tunnel}) 연결 중...")
        tunnel = PublicTunnel(provider=args.tunnel)
        try:
            public_url = tunnel.start(local_url=local_url, timeout=args.tunnel_timeout)
        except TunnelError as exc:
            print(f"[경고] 외부 공개 터널을 시작하지 못했습니다: {exc}")
            print("       로컬/LAN 모드로 계속 실행합니다.")
            tunnel = None

    print("=" * 64)
    print(f"  로컬 접속 : {local_url}")
    if args.host == "0.0.0.0":
        lan_ip = _detect_lan_ip()
        if lan_ip:
            print(f"  LAN  접속 : http://{lan_ip}:{actual_port}")
    if public_url:
        print(f"  외부 공개 : {public_url}")
        print("  -> 위 외부 공개 URL을 공유하면 전 세계 누구나 플레이할 수 있습니다.")
    print("  종료하려면 Ctrl+C를 누르세요.")
    print("=" * 64)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버를 종료합니다.")
    finally:
        if tunnel is not None:
            tunnel.stop()
        server.server_close()


if __name__ == "__main__":
    main()
