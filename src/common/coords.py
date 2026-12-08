"""15x15 렌주 보드 좌표 변환 및 플레이어 라벨 유틸리티."""

import re

from src.env.renju import BLACK, BOARD_SIZE, WHITE

_COORD_COL_ROW = re.compile(r"^([a-oA-O])\s*(\d{1,2})$")
_COORD_ROW_COL = re.compile(r"^(\d{1,2})\s*([a-oA-O])$")
_COORD_PAIR = re.compile(r"^(\d{1,2})\s*[,\s]\s*(\d{1,2})$")


def action_to_coord(action: int) -> str:
    """행동 인덱스(0..224)를 렌주 좌표 문자열(예: `h8`)로 변환합니다."""
    r, c = divmod(int(action), BOARD_SIZE)
    return f"{chr(ord('a') + c)}{r + 1}"


def coord_to_action(text: str) -> int:
    """좌표 문자열(`h8`, `H8`, `8h`, 또는 `row,col` 0-based)을 행동 인덱스(0..224)로 변환합니다."""
    s = text.strip()
    m = _COORD_COL_ROW.match(s)
    if m:
        col = ord(m.group(1).lower()) - ord("a")
        row = int(m.group(2)) - 1
    else:
        m = _COORD_ROW_COL.match(s)
        if m:
            row = int(m.group(1)) - 1
            col = ord(m.group(2).lower()) - ord("a")
        else:
            m = _COORD_PAIR.match(s)
            if not m:
                raise ValueError(f"좌표 형식을 인식할 수 없습니다: '{text}' (예: h8)")
            row = int(m.group(1))
            col = int(m.group(2))

    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"보드 범위(a1~o15)를 벗어난 좌표입니다: '{text}'")
    return row * BOARD_SIZE + col


def player_label(player: int) -> str:
    """플레이어 정수 상수(BLACK/WHITE/EMPTY)를 사람이 읽기 쉬운 라벨로 변환합니다."""
    if player == BLACK:
        return "흑(X)"
    if player == WHITE:
        return "백(O)"
    return "무승부"
