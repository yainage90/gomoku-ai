"""로컬 웹 서버를 외부에서 누구나 접속할 수 있게 공개하는 터널 유틸리티.

기본적으로 Tailscale Funnel(`tailscale funnel`)을 사용하여 고정 HTTPS 도메인
(`https://<machine>.<tailnet>.ts.net`)으로 전 세계 누구나 접속할 수 있게 공개합니다.
시스템 `tailscaled`가 꺼져 있어도 `~/.local/share/tailscale` 기반 userspace `tailscaled`를
자동으로 기동하여 `sudo` 없이 동작합니다.

대안으로 `--tunnel cloudflared` 또는 `--tunnel bore`도 지원합니다.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

TunnelProvider = Literal["tailscale", "cloudflared", "bore"]

_TAILSCALE_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.ts\.net(?::\d+)?")
_CLOUDFLARED_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_BORE_ADDR_RE = re.compile(r"(?:https?://)?(bore\.pub:\d+)")

DEFAULT_TAILSCALE_STATEDIR = Path.home() / ".local" / "share" / "tailscale"


class TunnelError(RuntimeError):
    """외부 공개 터널 시작 실패 예외."""


def find_executable(name: str) -> str | None:
    """PATH 및 ~/.local/bin 에서 터널 실행 파일을 탐색합니다."""
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def parse_tunnel_url(provider: TunnelProvider, line: str) -> str | None:
    """터널 프로세스 출력 한 줄에서 공개 URL을 추출합니다."""
    if provider == "tailscale":
        match = _TAILSCALE_URL_RE.search(line)
        return match.group(0).rstrip("/") if match else None
    if provider == "cloudflared":
        match = _CLOUDFLARED_URL_RE.search(line)
        return match.group(0) if match else None
    if provider == "bore":
        match = _BORE_ADDR_RE.search(line)
        return f"http://{match.group(1)}" if match else None
    return None


def build_tunnel_command(
    provider: TunnelProvider,
    executable: str,
    local_url: str,
    tailscale_socket: str | None = None,
) -> list[str]:
    """터널 백엔드별 실행 커맨드를 구성합니다."""
    parsed = urlparse(local_url)
    port = parsed.port or 8000

    if provider == "tailscale":
        cmd = [executable]
        if tailscale_socket:
            cmd.append(f"--socket={tailscale_socket}")
        cmd.extend(["funnel", str(port)])
        return cmd
    if provider == "cloudflared":
        return [
            executable,
            "tunnel",
            "--no-autoupdate",
            "--url",
            local_url,
        ]
    if provider == "bore":
        return [
            executable,
            "local",
            str(port),
            "--to",
            "bore.pub",
        ]
    raise TunnelError(f"지원하지 않는 터널 백엔드입니다: {provider}")


def _query_tailscale_status(
    tailscale_exe: str,
    socket_path: str | None = None,
) -> dict | None:
    """tailscale status --json 결과를 조회합니다. 연결 실패 시 None 반환."""
    cmd = [tailscale_exe]
    if socket_path:
        cmd.append(f"--socket={socket_path}")
    cmd.extend(["status", "--json"])
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not res.stdout.strip():
        return None
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _clear_tailscale_funnel_listener(
    tailscale_exe: str,
    socket_path: str | None = None,
) -> None:
    """이전 실행에서 남은 백그라운드 443 funnel 리스너를 정리합니다."""
    cmd = [tailscale_exe]
    if socket_path:
        cmd.append(f"--socket={socket_path}")
    cmd.extend(["funnel", "--https=443", "off"])
    try:
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass


class PublicTunnel:
    """서브프로세스 기반 외부 공개 터널 매니저."""

    def __init__(
        self,
        provider: TunnelProvider = "tailscale",
        executable: str | None = None,
        tailscale_statedir: Path = DEFAULT_TAILSCALE_STATEDIR,
    ) -> None:
        self.provider: TunnelProvider = provider
        self.executable = executable
        self.tailscale_statedir = tailscale_statedir
        self.public_url: str | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._daemon_proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._recent_logs: list[str] = []

    def _prepare_tailscale_socket(self, tailscale_exe: str, timeout: float) -> str | None:
        """실행 중인 tailscaled를 찾거나, userspace tailscaled를 자동 기동합니다."""
        # 1) 시스템 기본 tailscaled가 실행 중이면 그대로 사용
        sys_status = _query_tailscale_status(tailscale_exe, socket_path=None)
        if sys_status is not None and sys_status.get("BackendState") == "Running":
            return None

        # 2) userspace 소켓에 이미 떠있는 tailscaled 확인
        statedir = self.tailscale_statedir
        socket_path = str(statedir / "tailscaled.sock")
        user_status = _query_tailscale_status(tailscale_exe, socket_path=socket_path)
        if user_status is not None and user_status.get("BackendState") == "Running":
            return socket_path

        # 3) userspace tailscaled 직접 기동
        tailscaled_exe = find_executable("tailscaled")
        if not tailscaled_exe:
            raise TunnelError(
                "실행 중인 tailscaled를 찾을 수 없고 'tailscaled' 바이너리도 없습니다. "
                "tailscaled를 실행하거나 --tunnel cloudflared 를 사용해 주세요."
            )

        statedir.mkdir(parents=True, exist_ok=True)
        daemon_cmd = [
            tailscaled_exe,
            "--tun=userspace-networking",
            f"--statedir={statedir}",
            f"--socket={socket_path}",
        ]
        try:
            self._daemon_proc = subprocess.Popen(
                daemon_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError as exc:
            raise TunnelError(f"userspace tailscaled 실행에 실패했습니다: {exc}") from exc

        deadline = time.monotonic() + min(timeout, 15.0)
        last_state: str | None = None
        while time.monotonic() < deadline:
            if self._daemon_proc.poll() is not None:
                raise TunnelError(
                    f"userspace tailscaled가 예기치 않게 종료되었습니다 (exit={self._daemon_proc.returncode})."
                )
            status = _query_tailscale_status(tailscale_exe, socket_path=socket_path)
            if status is not None:
                last_state = str(status.get("BackendState", ""))
                if last_state == "Running":
                    return socket_path
                if last_state == "NeedsLogin":
                    self.stop()
                    raise TunnelError(
                        f"Tailscale 로그인이 필요합니다. 먼저 "
                        f"`tailscale --socket={socket_path} up`으로 로그인해 주세요."
                    )
            time.sleep(0.3)

        self.stop()
        raise TunnelError(
            f"userspace tailscaled 연결 시간이 초과되었습니다 (마지막 상태: {last_state or 'unknown'})."
        )

    def start(self, local_url: str, timeout: float = 25.0) -> str:
        """터널 프로세스를 실행하고 공개 URL이 발급될 때까지 대기합니다."""
        exe = self.executable or find_executable(self.provider)
        if not exe:
            raise TunnelError(
                f"'{self.provider}' 실행 파일을 찾을 수 없습니다. "
                f"PATH 또는 ~/.local/bin 에 '{self.provider}'를 설치해 주세요."
            )

        tailscale_socket: str | None = None
        if self.provider == "tailscale":
            tailscale_socket = self._prepare_tailscale_socket(exe, timeout=timeout)
            _clear_tailscale_funnel_listener(exe, socket_path=tailscale_socket)

        cmd = build_tunnel_command(
            self.provider,
            exe,
            local_url,
            tailscale_socket=tailscale_socket,
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self.stop()
            raise TunnelError(f"'{self.provider}' 실행에 실패했습니다: {exc}") from exc

        self._proc = proc
        self._recent_logs.clear()
        found_event = threading.Event()
        found_url: list[str] = []

        def _drain_output() -> None:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if len(self._recent_logs) < 40:
                    self._recent_logs.append(line)
                if not found_event.is_set():
                    url = parse_tunnel_url(self.provider, line)
                    if url:
                        found_url.append(url)
                        found_event.set()
            found_event.set()

        self._reader_thread = threading.Thread(
            target=_drain_output,
            name=f"tunnel-{self.provider}-reader",
            daemon=True,
        )
        self._reader_thread.start()

        if not found_event.wait(timeout=timeout):
            self.stop()
            raise TunnelError(
                f"'{self.provider}' 공개 URL 발급 시간이 초과되었습니다 ({timeout:.0f}초)."
            )

        if not found_url:
            rc = proc.poll()
            tail = " | ".join(self._recent_logs[-5:])
            self.stop()
            raise TunnelError(
                f"'{self.provider}' 터널이 공개 URL을 발급하지 못하고 종료되었습니다 "
                f"(exit={rc}). {tail}"
            )

        self.public_url = found_url[0]
        return self.public_url

    def stop(self) -> None:
        """실행 중인 터널(및 직접 기동한 tailscaled) 프로세스를 안전하게 종료합니다."""
        proc = self._proc
        self._proc = None
        _terminate_process(proc)

        daemon_proc = self._daemon_proc
        self._daemon_proc = None
        _terminate_process(daemon_proc)
