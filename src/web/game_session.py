"""웹 대국 세션 및 AI 난이도/엔진 관리 모듈.

도전자(사람)는 흑(선공) 또는 백(후공)을 선택할 수 있으며, AI는 반대 색으로 대국합니다.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.alphago.mcts import (
    DEFAULT_MCTS_CONFIG_PATH,
    AlphaGoEvaluator,
    AlphaGoMCTS,
    MCTSConfig,
    MCTSPlayer,
    PolicyPlayer,
)
from src.alphago_zero.mcts import (
    DEFAULT_ZERO_MCTS_CONFIG_PATH,
    AlphaGoZeroMCTS,
    DualHeadEvaluator,
    ZeroMCTSConfig,
    ZeroMCTSPlayer,
)
from src.common.coords import action_to_coord
from src.common.player import SearchPlayer, SearchResult
from src.env.renju import BLACK, BOARD_SIZE, DIRECTIONS, EMPTY, WHITE, RenjuEnv

HUMAN_COLOR = BLACK
AI_COLOR = WHITE
DEFAULT_SIMULATIONS = 240
DEFAULT_ZERO_SIMULATIONS = 640


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    description: str


AI_MODELS: dict[str, ModelSpec] = {
    "alphago": ModelSpec(
        key="alphago",
        label="AlphaGo 1",
        description=f"SL·RL 정책망 + 가치망 · MCTS {DEFAULT_SIMULATIONS}회",
    ),
    "alphago_zero": ModelSpec(
        key="alphago_zero",
        label="AlphaGo Zero",
        description=f"Self-Play 통합망 · MCTS {DEFAULT_ZERO_SIMULATIONS}회",
    ),
}

DEFAULT_MODEL = "alphago"


@dataclass(frozen=True)
class DifficultyPreset:
    key: str
    label: str
    description: str
    engine: str  # "policy" | "mcts"
    simulations: int = 0


DIFFICULTY_PRESETS: dict[str, DifficultyPreset] = {
    "easy": DifficultyPreset(
        key="easy",
        label="입문",
        description="RL 정책망 단독 (즉각 응수)",
        engine="policy",
        simulations=0,
    ),
    "normal": DifficultyPreset(
        key="normal",
        label="중수",
        description="MCTS 240회 탐색",
        engine="mcts",
        simulations=DEFAULT_SIMULATIONS,
    ),
    "hard": DifficultyPreset(
        key="hard",
        label="고수",
        description="AlphaGo MCTS 400회 탐색",
        engine="mcts",
        simulations=400,
    ),
    "master": DifficultyPreset(
        key="master",
        label="최강",
        description="AlphaGo MCTS 800회 탐색",
        engine="mcts",
        simulations=800,
    ),
}

DEFAULT_DIFFICULTY = "normal"


def find_winning_line(env: RenjuEnv) -> list[list[int]]:
    """대국이 승리로 종료된 경우 승리한 5목(백은 5목 이상) 좌표를 정렬된 [[r, c], ...]로 반환합니다."""
    if not env.done or env.winner == EMPTY or not env.move_history:
        return []

    last_action = env.move_history[-1]
    r0, c0 = divmod(last_action, BOARD_SIZE)
    color = env.winner

    for dr, dc in DIRECTIONS:
        stones = [(r0, c0)]
        nr, nc = r0 + dr, c0 + dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and env.board[nr, nc] == color:
            stones.append((nr, nc))
            nr += dr
            nc += dc
        nr, nc = r0 - dr, c0 - dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and env.board[nr, nc] == color:
            stones.append((nr, nc))
            nr -= dr
            nc -= dc

        if (color == BLACK and len(stones) == 5) or (color == WHITE and len(stones) >= 5):
            stones.sort()
            return [[r, c] for r, c in stones]

    return []


FORBIDDEN_REASON_MESSAGES: dict[str, str] = {
    "double_three": "흑은 3x3 금지입니다.",
    "double_four": "흑은 4x4 금지입니다.",
    "overline": "흑은 6목 이상 금지입니다.",
}


def compute_forbidden_reasons(env: RenjuEnv) -> dict[str, str]:
    """현재 흑 차례일 때 금수 위치별 사유 {"r,c": reason} 매핑을 반환합니다."""
    if env.done or env.current_player != BLACK:
        return {}
    legal_mask = env.get_legal_mask()
    reasons: dict[str, str] = {}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if env.board[r, c] == EMPTY and not legal_mask[r * BOARD_SIZE + c]:
                reason = env.get_forbidden_reason(r, c)
                if reason is not None:
                    reasons[f"{r},{c}"] = reason
    return reasons


def compute_forbidden_points(env: RenjuEnv) -> list[list[int]]:
    """현재 흑 차례일 때 금수(3-3, 4-4, 장목) 위치 [[r, c], ...] 목록을 반환합니다."""
    if env.done or env.current_player != BLACK:
        return []
    legal_mask = env.get_legal_mask()
    forbidden: list[list[int]] = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if env.board[r, c] == EMPTY and not legal_mask[r * BOARD_SIZE + c]:
                forbidden.append([r, c])
    return forbidden


class ModelRegistry:
    """학습된 AlphaGo 1 / AlphaGo Zero 모델을 1회 로드하여 세션 간 공유합니다."""

    def __init__(
        self,
        config_path: Path = DEFAULT_MCTS_CONFIG_PATH,
        rl_policy_ckpt: Path = Path("checkpoints/alphago/rl_policy/best.pt"),
        zero_config_path: Path = DEFAULT_ZERO_MCTS_CONFIG_PATH,
        zero_checkpoint: Path | None = None,
        simulations: int | None = DEFAULT_SIMULATIONS,
        zero_simulations: int | None = DEFAULT_ZERO_SIMULATIONS,
        models: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        enabled = tuple(models) if models else tuple(AI_MODELS.keys())
        unknown = [m for m in enabled if m not in AI_MODELS]
        if unknown:
            raise ValueError(f"지원하지 않는 AI 모델입니다: {unknown}")
        # 제공할 모델 (로드도 이 모델들만 수행)
        self.models: tuple[str, ...] = tuple(m for m in AI_MODELS if m in enabled)
        if simulations is not None and simulations <= 0:
            raise ValueError("simulations는 1 이상의 정수여야 합니다.")
        if zero_simulations is not None and zero_simulations <= 0:
            raise ValueError("zero_simulations는 1 이상의 정수여야 합니다.")
        self.config = MCTSConfig.from_file(config_path)
        self.zero_config = ZeroMCTSConfig.from_file(zero_config_path)
        if zero_checkpoint is not None:
            self.zero_config.checkpoint = Path(zero_checkpoint)
        self.rl_policy_ckpt = rl_policy_ckpt
        self.simulations = simulations
        self.zero_simulations = zero_simulations
        self._lock = threading.Lock()
        self._evaluator: AlphaGoEvaluator | None = None
        self._policy_player: PolicyPlayer | None = None
        self._zero_evaluator: DualHeadEvaluator | None = None

    @property
    def default_model(self) -> str:
        return DEFAULT_MODEL if DEFAULT_MODEL in self.models else self.models[0]

    def validate_model(self, model: str) -> None:
        if model not in AI_MODELS:
            raise ValueError(f"지원하지 않는 AI 모델입니다: {model}")
        if model not in self.models:
            raise ValueError(f"현재 서버에서 제공하지 않는 AI 모델입니다: {model}")

    def get_simulations(self, model: str = DEFAULT_MODEL) -> int | None:
        if model == "alphago_zero":
            return self.zero_simulations
        return self.simulations

    def load(self) -> None:
        with self._lock:
            if "alphago" in self.models and self._evaluator is None:
                self._evaluator = AlphaGoEvaluator.from_config(self.config)
            if "alphago" in self.models and self._policy_player is None:
                ckpt = (
                    self.rl_policy_ckpt
                    if self.rl_policy_ckpt.exists()
                    else self.config.policy_checkpoint
                )
                self._policy_player = PolicyPlayer(
                    ckpt,
                    device=self.config.device,
                    temperature=0.0,
                    name="RL-Policy",
                )
            if "alphago_zero" in self.models and self._zero_evaluator is None:
                self._zero_evaluator = DualHeadEvaluator.from_config(self.zero_config)

    def create_mcts_player(self, model: str = DEFAULT_MODEL) -> SearchPlayer:
        self.validate_model(model)
        self.load()
        if model == "alphago_zero":
            assert self._zero_evaluator is not None
            return ZeroMCTSPlayer(
                AlphaGoZeroMCTS(evaluator=self._zero_evaluator, config=self.zero_config),
                name="AlphaGoZero-MCTS",
            )
        assert self._evaluator is not None
        return MCTSPlayer(
            AlphaGoMCTS(evaluator=self._evaluator, config=self.config),
            name="AlphaGo-MCTS",
        )

    def get_policy_player(self) -> PolicyPlayer:
        self.load()
        assert self._policy_player is not None
        return self._policy_player

    def get_zero_evaluator(self) -> DualHeadEvaluator:
        self.load()
        assert self._zero_evaluator is not None
        return self._zero_evaluator


class GameSession:
    """단일 웹 대국 세션 상태 (도전자 흑/백 및 AI 모델 선택 지원)."""

    def __init__(
        self,
        session_id: str,
        registry: ModelRegistry,
        difficulty: str = DEFAULT_DIFFICULTY,
        human_color: int = BLACK,
        model: str | None = None,
    ) -> None:
        if model is None:
            model = registry.default_model
        registry.validate_model(model)
        self.session_id = session_id
        self.registry = registry
        self.difficulty = difficulty if difficulty in DIFFICULTY_PRESETS else DEFAULT_DIFFICULTY
        self.model = model
        self.human_color = BLACK if human_color == BLACK else WHITE
        self.ai_color = -self.human_color
        self.env = RenjuEnv()
        self.mcts_player: SearchPlayer = registry.create_mcts_player(self.model)
        self.lock = threading.Lock()
        self.resigned_by: int = EMPTY
        # 마지막 AI 탐색 통계 (흑 기준 승률 0..1)
        self.black_win_rate: float = 0.5
        self.last_ai_meta: dict[str, Any] | None = None

        # 도전자가 백(후공)이면 AI(흑)가 선공 착수
        if self.human_color == WHITE:
            self._run_ai_move()

    def set_difficulty(self, difficulty: str) -> None:
        if difficulty not in DIFFICULTY_PRESETS:
            raise ValueError(f"지원하지 않는 난이도입니다: {difficulty}")
        self.difficulty = difficulty

    def set_model(self, model: str) -> None:
        self.registry.validate_model(model)
        if model != self.model:
            self.model = model
            self.mcts_player = self.registry.create_mcts_player(model)

    def reset(
        self,
        difficulty: str | None = None,
        human_color: int | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if difficulty is not None:
                self.set_difficulty(difficulty)
            if model is not None:
                self.set_model(model)
            if human_color is not None:
                self.human_color = BLACK if human_color == BLACK else WHITE
                self.ai_color = -self.human_color
            self.env.reset()
            self.mcts_player.reset()
            self.resigned_by = EMPTY
            self.black_win_rate = 0.5
            self.last_ai_meta = None
            ai_opening = None
            if self.human_color == WHITE:
                ai_meta = self._run_ai_move()
                ar, ac = divmod(ai_meta["action"], BOARD_SIZE)
                ai_opening = {
                    "row": ar,
                    "col": ac,
                    "coord": ai_meta["coord"],
                    "color": "black",
                    "meta": ai_meta,
                }
            payload = self.serialize()
            if ai_opening is not None:
                payload["ai_move"] = ai_opening
            return payload

    def _run_ai_move(self) -> dict[str, Any]:
        preset = DIFFICULTY_PRESETS[self.difficulty]
        ai_is_black = self.ai_color == BLACK
        if preset.engine == "policy":
            if self.model == "alphago_zero":
                evaluator = self.registry.get_zero_evaluator()
                legal_mask = self.env.get_legal_mask()
                probs, val_ai = evaluator.evaluate_single(self.env, legal_mask)
                action = int(np.argmax(probs))
            else:
                policy = self.registry.get_policy_player()
                action = policy.select_move(self.env)
                assert isinstance(self.mcts_player, MCTSPlayer)
                val_ai = float(self.mcts_player.mcts.evaluator.predict_value(self.env))
            ai_wr = 0.5 * (float(val_ai) + 1.0)
            self.black_win_rate = float(np.clip(ai_wr if ai_is_black else 1.0 - ai_wr, 0.0, 1.0))
            meta = {
                "action": action,
                "coord": action_to_coord(action),
                "simulations": 0,
                "elapsed_sec": 0.01,
                "ai_win_rate": round(ai_wr, 4),
                "black_win_rate": round(self.black_win_rate, 4),
                "engine": "policy",
                "model": self.model,
            }
            self.env.step(action)
            self.mcts_player.notify_move(action)
            self.last_ai_meta = meta
            return meta

        model_sims = self.registry.get_simulations(self.model)
        sims = model_sims if model_sims is not None else preset.simulations
        res: SearchResult = self.mcts_player.select_move(
            self.env,
            num_simulations=sims,
        )
        # res.win_rate는 현재 차례(AI) 기준 승률
        self.black_win_rate = float(
            np.clip(res.win_rate if ai_is_black else 1.0 - res.win_rate, 0.0, 1.0)
        )
        meta = {
            "action": int(res.action),
            "coord": action_to_coord(res.action),
            "simulations": int(res.simulations),
            "elapsed_sec": round(float(res.elapsed_sec), 3),
            "ai_win_rate": round(float(res.win_rate), 4),
            "black_win_rate": round(self.black_win_rate, 4),
            "engine": "mcts",
            "model": self.model,
            "top_moves": [
                {
                    "row": int(m["action"]) // BOARD_SIZE,
                    "col": int(m["action"]) % BOARD_SIZE,
                    "coord": action_to_coord(int(m["action"])),
                    "visits": int(m["visits"]),
                    "win_rate": round(0.5 * (float(m["q_value"]) + 1.0), 4),
                }
                for m in res.top_moves[:3]
            ],
        }
        self.env.step(res.action)
        self.mcts_player.notify_move(res.action)
        self.last_ai_meta = meta
        return meta

    def play_human_move(self, row: int, col: int) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.resigned_by != EMPTY:
                raise ValueError("이미 종료된 대국입니다.")
            if self.env.current_player != self.human_color:
                raise ValueError("현재 도전자의 차례가 아닙니다.")
            if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
                raise ValueError("보드 범위를 벗어난 좌표입니다.")

            action = row * BOARD_SIZE + col
            if self.env.board[row, col] != EMPTY:
                raise ValueError("이미 돌이 놓여 있는 자리입니다.")
            if self.human_color == BLACK:
                forbidden_reason = self.env.get_forbidden_reason(row, col)
                if forbidden_reason is not None:
                    raise ValueError(
                        FORBIDDEN_REASON_MESSAGES.get(
                            forbidden_reason,
                            "흑은 해당 자리에 둘 수 없습니다.",
                        )
                    )

            # 1. 도전자 착수
            self.env.step(action)
            self.mcts_player.notify_move(action)
            human_move = {
                "row": row,
                "col": col,
                "coord": action_to_coord(action),
                "color": "black" if self.human_color == BLACK else "white",
            }

            # 2. 승리 또는 무승부면 AI 응수 없이 종료
            ai_move = None
            if not self.env.done:
                ai_meta = self._run_ai_move()
                ar, ac = divmod(ai_meta["action"], BOARD_SIZE)
                ai_move = {
                    "row": ar,
                    "col": ac,
                    "coord": ai_meta["coord"],
                    "color": "black" if self.ai_color == BLACK else "white",
                    "meta": ai_meta,
                }
            if self.env.done:
                if self.env.winner == BLACK:
                    self.black_win_rate = 1.0
                elif self.env.winner == WHITE:
                    self.black_win_rate = 0.0

            payload = self.serialize()
            payload["human_move"] = human_move
            payload["ai_move"] = ai_move
            return payload

    def undo(self) -> dict[str, Any]:
        with self.lock:
            min_moves = 1 if self.human_color == WHITE else 0
            if len(self.env.move_history) <= min_moves:
                raise ValueError("무를 수 있는 착수 기록이 없습니다.")

            if self.resigned_by != EMPTY:
                self.resigned_by = EMPTY
                return self.serialize()

            steps = 1 if self.env.current_player == self.ai_color or len(self.env.move_history) == 1 else 2
            for _ in range(steps):
                if len(self.env.move_history) > min_moves:
                    self.env.undo()
            self.mcts_player.reset()
            if len(self.env.move_history) == 0:
                self.black_win_rate = 0.5
                self.last_ai_meta = None
            return self.serialize()

    def resign(self) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.resigned_by != EMPTY:
                raise ValueError("이미 종료된 대국입니다.")
            self.resigned_by = self.human_color
            self.black_win_rate = 0.0 if self.human_color == BLACK else 1.0
            return self.serialize()

    def hint(self) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.resigned_by != EMPTY:
                raise ValueError("종료된 대국에서는 힌트를 사용할 수 없습니다.")
            if self.env.current_player != self.human_color:
                raise ValueError("현재 도전자의 차례가 아닙니다.")

            preset = DIFFICULTY_PRESETS[self.difficulty]
            sims = 120 if preset.engine == "policy" else min(max(preset.simulations, 120), 200)
            res = self.mcts_player.select_move(self.env, num_simulations=sims)
            hr, hc = divmod(res.action, BOARD_SIZE)
            human_is_black = self.human_color == BLACK
            self.black_win_rate = float(
                np.clip(res.win_rate if human_is_black else 1.0 - res.win_rate, 0.0, 1.0)
            )
            return {
                "row": hr,
                "col": hc,
                "coord": action_to_coord(res.action),
                "black_win_rate": round(self.black_win_rate, 4),
                "simulations": int(res.simulations),
                "elapsed_sec": round(float(res.elapsed_sec), 3),
            }

    def serialize(self) -> dict[str, Any]:
        done = bool(self.env.done or self.resigned_by != EMPTY)
        if self.resigned_by != EMPTY:
            winner = "white" if self.resigned_by == BLACK else "black"
            win_reason = "resign"
        elif self.env.done:
            if self.env.winner == BLACK:
                winner = "black"
                win_reason = "five"
            elif self.env.winner == WHITE:
                winner = "white"
                win_reason = "five"
            else:
                winner = "draw"
                win_reason = "draw"
        else:
            winner = None
            win_reason = None

        moves = []
        for idx, act in enumerate(self.env.move_history):
            r, c = divmod(act, BOARD_SIZE)
            moves.append(
                {
                    "ply": idx + 1,
                    "row": r,
                    "col": c,
                    "coord": action_to_coord(act),
                    "color": "black" if idx % 2 == 0 else "white",
                }
            )

        last_move = moves[-1] if moves else None
        forbidden_reasons = (
            compute_forbidden_reasons(self.env)
            if (not done and self.human_color == BLACK)
            else {}
        )
        forbidden = [
            [int(r), int(c)]
            for key in forbidden_reasons
            for r, c in (key.split(","),)
        ]

        return {
            "session_id": self.session_id,
            "board_size": BOARD_SIZE,
            "board": self.env.board.tolist(),
            "current_player": "black" if self.env.current_player == BLACK else "white",
            "human_color": "black" if self.human_color == BLACK else "white",
            "ai_color": "black" if self.ai_color == BLACK else "white",
            "difficulty": self.difficulty,
            "model": self.model,
            "model_label": AI_MODELS[self.model].label,
            "models": [
                {
                    "key": m.key,
                    "label": m.label,
                    "description": m.description,
                }
                for m in AI_MODELS.values()
                if m.key in self.registry.models
            ],
            "simulations": self.registry.get_simulations(self.model),
            "simulations_by_model": {
                k: v
                for k, v in (
                    ("alphago", self.registry.simulations),
                    ("alphago_zero", self.registry.zero_simulations),
                )
                if k in self.registry.models
            },
            "difficulties": [
                {
                    "key": p.key,
                    "label": p.label,
                    "description": p.description,
                }
                for p in DIFFICULTY_PRESETS.values()
            ],
            "done": done,
            "winner": winner,
            "win_reason": win_reason,
            "winning_line": find_winning_line(self.env) if self.env.done else [],
            "forbidden": forbidden,
            "forbidden_reasons": forbidden_reasons,
            "moves": moves,
            "last_move": last_move,
            "move_count": len(moves),
            "black_win_rate": round(self.black_win_rate, 4),
            "last_ai_meta": self.last_ai_meta,
        }


class SessionManager:
    """인메모리 웹 세션 스토어."""

    def __init__(self, registry: ModelRegistry, max_sessions: int = 64) -> None:
        self.registry = registry
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: dict[str, GameSession] = {}

    def create(
        self,
        difficulty: str = DEFAULT_DIFFICULTY,
        human_color: int = BLACK,
        model: str | None = None,
    ) -> GameSession:
        sid = uuid.uuid4().hex[:12]
        session = GameSession(
            sid,
            self.registry,
            difficulty=difficulty,
            human_color=human_color,
            model=model,
        )
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                oldest_key = next(iter(self._sessions))
                del self._sessions[oldest_key]
            self._sessions[sid] = session
        return session

    def get(self, session_id: str) -> GameSession | None:
        with self._lock:
            return self._sessions.get(session_id)
