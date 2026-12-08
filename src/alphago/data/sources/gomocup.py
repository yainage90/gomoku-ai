"""Gomocup 연도별 결과 zip(`gomocup<연도>results.zip`)에서 Renju 리그 기보(.psq)를 읽습니다.

zip은 압축을 풀지 않고 `zipfile`로 직접 읽습니다(외부 파일을 디스크에 풀지 않음).

psq 포맷:
    Piskvorky 15x15, 11:11, 0     <- 헤더 (보드 크기)
    10,8,0                        <- x,y,소요시간(ms), 1-base 좌표. 첫 수가 흑
    ...
    SQUIRREL24.zip                <- 선(흑) 엔진
    RAPFI24.zip                   <- 후(백) 엔진
    -1
    1,Renju                       <- 룰
맨 앞의 소요시간 0인 수들은 대회가 지정한 오프닝(4~5수)입니다.
"""

import re
import zipfile
from pathlib import Path

from src.alphago.data.corpus import RawGame
from src.env.renju import BOARD_SIZE

MOVE_RE = re.compile(r"^(-?\d+),(-?\d+),(-?\d+)$")
ELO_RE = re.compile(r"^\s*\d+\.\s+(.+?)\s+(-?\d+)\s*$")  # "1. RAPFI24 2309"
MAX_OPENING_MOVES = 5

DEFAULT_ZIP_DIR = Path("dataset/gomocup/zips")


def _engine_key(name: str) -> str:
    name = name.strip()
    if name.lower().endswith(".zip"):
        name = name[:-4]
    return name.upper()


def parse_elo_table(text: str) -> dict[str, int]:
    """`_result.txt`의 '순위. 엔진명 Elo' 줄에서 {엔진명: Elo}를 읽습니다."""
    elos: dict[str, int] = {}
    for line in text.splitlines():
        m = ELO_RE.match(line)
        if m:
            elos[_engine_key(m.group(1))] = int(m.group(2))
    return elos


# 파일명 `<a>_<b>_<round>_<r>.psq`의 마지막 숫자: 1=선(흑)승, 2=후(백)승, 0=무승부
# (2024년 오목으로 끝난 1925판에서 보드 판정과 100% 일치 확인)
FILENAME_RESULT = {"1": 1, "2": -1, "0": 0}


def _result_from_filename(name: str) -> int | None:
    stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return FILENAME_RESULT.get(stem.rsplit("_", 1)[-1])


def parse_psq(text: str) -> tuple[list[int], int, list[str]] | None:
    """psq 텍스트를 (착수 인덱스 목록, 오프닝 수, 엔진명 목록)으로 파싱합니다. 15x15가 아니면 None."""
    lines = [ln.strip() for ln in text.splitlines()]
    if not lines or "15x15" not in lines[0]:
        return None
    moves: list[int] = []
    leading_zero = 0
    counting_opening = True
    i = 1
    while i < len(lines):
        m = MOVE_RE.match(lines[i])
        if not m:
            break
        x, y, t = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= x <= BOARD_SIZE and 1 <= y <= BOARD_SIZE):
            return [], 0, []  # 범위 밖 좌표 → 상위에서 invalid로 처리
        moves.append((y - 1) * BOARD_SIZE + (x - 1))
        if counting_opening and t == 0:
            leading_zero += 1
        else:
            counting_opening = False
        i += 1
    engines = [ln for ln in lines[i:] if ln and not MOVE_RE.match(ln) and not ln.lstrip("-").isdigit()]
    engines = [e for e in engines if "," not in e][:2]
    return moves, min(leading_zero, MAX_OPENING_MOVES), engines


def iter_gomocup_renju(zip_path: Path, year: int) -> tuple[list[RawGame], dict[str, int]]:
    """한 연도 zip의 Renju 리그 기보를 RawGame 목록으로 읽습니다."""
    stats = {"psq_files": 0, "not_15x15": 0, "parsed": 0}
    games: list[RawGame] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        renju_dirs = sorted({n.split("/")[0] for n in names if n.split("/")[0].lower().startswith("renju")})
        for d in renju_dirs:
            elos: dict[str, int] = {}
            res_name = f"{d}/_result.txt"
            if res_name in names:
                elos = parse_elo_table(zf.read(res_name).decode("utf-8", errors="replace"))
            for n in names:
                if not (n.startswith(d + "/") and n.lower().endswith(".psq")):
                    continue
                stats["psq_files"] += 1
                parsed = parse_psq(zf.read(n).decode("utf-8", errors="replace"))
                if parsed is None:
                    stats["not_15x15"] += 1
                    continue
                moves, opening, engines = parsed
                black = _engine_key(engines[0]) if len(engines) > 0 else ""
                white = _engine_key(engines[1]) if len(engines) > 1 else ""
                games.append(
                    RawGame(
                        source="gomocup",
                        moves=moves,
                        result=_result_from_filename(n),
                        year=year,
                        game_id=len(games),
                        policy_start=opening,
                        black_elo=elos.get(black, 0),
                        white_elo=elos.get(white, 0),
                        meta={"file": n, "black": black, "white": white},
                    )
                )
                stats["parsed"] += 1
    return games, stats


def load_all_years(zip_dir: Path = DEFAULT_ZIP_DIR) -> tuple[list[RawGame], dict[int, dict[str, int]]]:
    all_games: list[RawGame] = []
    per_year: dict[int, dict[str, int]] = {}
    for zp in sorted(zip_dir.glob("gomocup*results.zip")):
        m = re.search(r"gomocup(\d{4})results", zp.name)
        if not m:
            continue
        year = int(m.group(1))
        games, stats = iter_gomocup_renju(zp, year)
        all_games.extend(games)
        per_year[year] = stats
    return all_games, per_year
