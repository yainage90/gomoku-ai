#include <stdint.h>
#include <string.h>

#define BOARD_SIZE 15
#define NUM_CELLS 225
#define EMPTY 0
#define BLACK 1
#define WHITE -1

static const int DR[4] = {0, 1, 1, 1};
static const int DC[4] = {1, 0, 1, -1};

static inline int count_consecutive(const int8_t *b, int r, int c, int dr, int dc, int8_t color) {
    int count = 1;
    int nr = r + dr;
    int nc = c + dc;
    while (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE && b[nr * BOARD_SIZE + nc] == color) {
        count++;
        nr += dr;
        nc += dc;
    }
    nr = r - dr;
    nc = c - dc;
    while (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE && b[nr * BOARD_SIZE + nc] == color) {
        count++;
        nr -= dr;
        nc -= dc;
    }
    return count;
}

static inline int is_exact_five(const int8_t *b, int r, int c, int8_t color) {
    for (int i = 0; i < 4; i++) {
        if (count_consecutive(b, r, c, DR[i], DC[i], color) == 5) {
            return 1;
        }
    }
    return 0;
}

static inline int is_five_or_more(const int8_t *b, int r, int c, int8_t color) {
    for (int i = 0; i < 4; i++) {
        if (count_consecutive(b, r, c, DR[i], DC[i], color) >= 5) {
            return 1;
        }
    }
    return 0;
}

static inline int has_overline(const int8_t *b, int r, int c, int8_t color) {
    for (int i = 0; i < 4; i++) {
        if (count_consecutive(b, r, c, DR[i], DC[i], color) >= 6) {
            return 1;
        }
    }
    return 0;
}

static int find_five_makers(int8_t *b, int r, int c, int dr, int dc, int *makers) {
    int n = 0;
    for (int s = 0; s < 2; s++) {
        int sign = (s == 0) ? 1 : -1;
        for (int step = 1; step <= 4; step++) {
            int k = sign * step;
            int nr = r + k * dr;
            int nc = c + k * dc;
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                break;
            }
            int idx = nr * BOARD_SIZE + nc;
            int8_t cell = b[idx];
            if (cell == WHITE) {
                break;
            }
            if (cell == EMPTY) {
                b[idx] = BLACK;
                int is_five = (count_consecutive(b, r, c, dr, dc, BLACK) == 5);
                b[idx] = EMPTY;
                if (is_five) {
                    makers[n++] = k;
                }
            }
        }
    }
    return n;
}

static int count_fours_in_direction(int8_t *b, int r, int c, int dr, int dc) {
    int makers[8];
    int n = find_five_makers(b, r, c, dr, dc, makers);
    if (n <= 1) {
        return n;
    }
    if (n == 2) {
        int k1 = makers[0] < makers[1] ? makers[0] : makers[1];
        int k2 = makers[0] < makers[1] ? makers[1] : makers[0];
        if (k2 - k1 == 5) {
            int all_black = 1;
            for (int k = k1 + 1; k < k2; k++) {
                if (b[(r + k * dr) * BOARD_SIZE + (c + k * dc)] != BLACK) {
                    all_black = 0;
                    break;
                }
            }
            if (all_black) {
                return 1;
            }
        }
        return 2;
    }
    return 2;
}

static int is_open_four_in_direction(int8_t *b, int r, int c, int dr, int dc) {
    int makers[8];
    int n = find_five_makers(b, r, c, dr, dc, makers);
    if (n != 2) {
        return 0;
    }
    int k1 = makers[0] < makers[1] ? makers[0] : makers[1];
    int k2 = makers[0] < makers[1] ? makers[1] : makers[0];
    if (k2 - k1 != 5) {
        return 0;
    }
    for (int k = k1 + 1; k < k2; k++) {
        if (b[(r + k * dr) * BOARD_SIZE + (c + k * dc)] != BLACK) {
            return 0;
        }
    }
    return 1;
}

static int get_forbidden_reason_mut(int8_t *b, int row, int col);

static int is_open_three_in_direction(int8_t *b, int r, int c, int dr, int dc) {
    for (int s = 0; s < 2; s++) {
        int sign = (s == 0) ? 1 : -1;
        for (int step = 1; step <= 3; step++) {
            int nr = r + sign * step * dr;
            int nc = c + sign * step * dc;
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                break;
            }
            int idx = nr * BOARD_SIZE + nc;
            int8_t cell = b[idx];
            if (cell == WHITE) {
                break;
            }
            if (cell == EMPTY) {
                b[idx] = BLACK;
                int makes_five = is_exact_five(b, nr, nc, BLACK);
                int makes_open_four = (
                    !makes_five &&
                    count_consecutive(b, r, c, dr, dc, BLACK) == 4 &&
                    is_open_four_in_direction(b, r, c, dr, dc)
                );
                b[idx] = EMPTY;
                if (makes_open_four && get_forbidden_reason_mut(b, nr, nc) == 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int get_forbidden_reason_mut(int8_t *b, int row, int col) {
    int idx = row * BOARD_SIZE + col;
    if (b[idx] != EMPTY) {
        return 0;
    }

    b[idx] = BLACK;
    int reason = 0;

    if (is_exact_five(b, row, col, BLACK)) {
        reason = 0;
    } else if (has_overline(b, row, col, BLACK)) {
        reason = 1;
    } else {
        int four_count = 0;
        int dir_has_four[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            int fours = count_fours_in_direction(b, row, col, DR[i], DC[i]);
            if (fours > 0) {
                dir_has_four[i] = 1;
                four_count += fours;
                if (four_count >= 2) {
                    reason = 2;
                    break;
                }
            }
        }
        if (reason == 0) {
            int three_count = 0;
            for (int i = 0; i < 4; i++) {
                if (dir_has_four[i]) {
                    continue;
                }
                if (is_open_three_in_direction(b, row, col, DR[i], DC[i])) {
                    three_count++;
                    if (three_count >= 2) {
                        reason = 3;
                        break;
                    }
                }
            }
        }
    }

    b[idx] = EMPTY;
    return reason;
}

int renju_get_forbidden_reason(const int8_t *board_in, int row, int col) {
    if (row < 0 || row >= BOARD_SIZE || col < 0 || col >= BOARD_SIZE) {
        return 0;
    }
    if (board_in[row * BOARD_SIZE + col] != EMPTY) {
        return 0;
    }
    int8_t b[NUM_CELLS];
    memcpy(b, board_in, NUM_CELLS);
    return get_forbidden_reason_mut(b, row, col);
}

void renju_get_legal_mask(const int8_t *board_in, int current_player, uint8_t *out_mask) {
    int8_t b[NUM_CELLS];
    memcpy(b, board_in, NUM_CELLS);

    if (current_player == WHITE) {
        for (int i = 0; i < NUM_CELLS; i++) {
            out_mask[i] = (b[i] == EMPTY) ? 1 : 0;
        }
        return;
    }

    int black_total = 0;
    for (int i = 0; i < NUM_CELLS; i++) {
        if (b[i] == BLACK) {
            black_total++;
            out_mask[i] = 0;
        } else {
            out_mask[i] = (b[i] == EMPTY) ? 1 : 0;
        }
    }
    if (black_total < 4) {
        return;
    }

    for (int r = 0; r < BOARD_SIZE; r++) {
        for (int c = 0; c < BOARD_SIZE; c++) {
            int idx = r * BOARD_SIZE + c;
            if (!out_mask[idx]) {
                continue;
            }
            int has_ge4 = 0;
            int dirs_ge2 = 0;
            for (int d = 0; d < 4; d++) {
                int dr = DR[d];
                int dc = DC[d];
                int cnt = 0;
                for (int s = 0; s < 2; s++) {
                    int sign = (s == 0) ? 1 : -1;
                    for (int step = 1; step <= 4; step++) {
                        int nr = r + sign * step * dr;
                        int nc = c + sign * step * dc;
                        if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                            break;
                        }
                        if (b[nr * BOARD_SIZE + nc] == BLACK) {
                            cnt++;
                        }
                    }
                }
                if (cnt >= 4) {
                    has_ge4 = 1;
                    break;
                }
                if (cnt >= 2) {
                    dirs_ge2++;
                }
            }
            if ((has_ge4 || dirs_ge2 >= 2) && get_forbidden_reason_mut(b, r, c) != 0) {
                out_mask[idx] = 0;
            }
        }
    }
}

int renju_find_winning_moves(const int8_t *board_in, int target_color, int32_t *out_moves) {
    int8_t b[NUM_CELLS];
    memcpy(b, board_in, NUM_CELLS);

    int color_total = 0;
    int8_t tc = (int8_t)target_color;
    for (int i = 0; i < NUM_CELLS; i++) {
        if (b[i] == tc) {
            color_total++;
        }
    }
    if (color_total < 4) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r < BOARD_SIZE; r++) {
        for (int c = 0; c < BOARD_SIZE; c++) {
            int idx = r * BOARD_SIZE + c;
            if (b[idx] != EMPTY) {
                continue;
            }
            int has_axis_4 = 0;
            for (int d = 0; d < 4; d++) {
                int dr = DR[d];
                int dc = DC[d];
                int cnt = 0;
                for (int s = 0; s < 2; s++) {
                    int sign = (s == 0) ? 1 : -1;
                    for (int step = 1; step <= 4; step++) {
                        int nr = r + sign * step * dr;
                        int nc = c + sign * step * dc;
                        if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                            break;
                        }
                        if (b[nr * BOARD_SIZE + nc] == tc) {
                            cnt++;
                        }
                    }
                }
                if (cnt >= 4) {
                    has_axis_4 = 1;
                    break;
                }
            }
            if (!has_axis_4) {
                continue;
            }
            b[idx] = tc;
            int win = (tc == BLACK) ? is_exact_five(b, r, c, BLACK) : is_five_or_more(b, r, c, WHITE);
            b[idx] = EMPTY;
            if (win) {
                out_moves[count++] = idx;
            }
        }
    }
    return count;
}

/* ===================================================================================
 * 전술 규칙 (MCTS 보조): 즉승 / 필수 방어 / 패배 확정 / VCF(연속 4 공격) 탐색
 * =================================================================================== */

#define TAC_NONE 0
#define TAC_WIN_NOW 1
#define TAC_FORCED 2
#define TAC_LOSE 3
#define TAC_VCF_WIN 4

/* 보드의 모든 5칸 창(가로/세로/대각 2방향, 총 572개) 인덱스 테이블 */
#define NUM_WINDOWS 572
static int16_t WINDOWS[NUM_WINDOWS][5];
static int windows_ready = 0;

static void init_windows(void) {
    if (windows_ready) {
        return;
    }
    int n = 0;
    for (int d = 0; d < 4; d++) {
        for (int r = 0; r < BOARD_SIZE; r++) {
            for (int c = 0; c < BOARD_SIZE; c++) {
                int er = r + 4 * DR[d], ec = c + 4 * DC[d];
                if (er < 0 || er >= BOARD_SIZE || ec < 0 || ec >= BOARD_SIZE) {
                    continue;
                }
                for (int k = 0; k < 5; k++) {
                    WINDOWS[n][k] = (int16_t)((r + k * DR[d]) * BOARD_SIZE + (c + k * DC[d]));
                }
                n++;
            }
        }
    }
    windows_ready = 1;
}

/* tc가 한 수로 5목(흑은 정확히 5)을 만드는 빈칸을 최대 max_out개까지 수집해 개수를 반환합니다.
 * 후보: 상대 돌 없이 자기 돌 4개 + 빈칸 1개인 5칸 창의 빈칸 → 실제 5목 여부 확인 */
static int collect_win_spots(int8_t *b, int8_t tc, int32_t *out, int max_out) {
    init_windows();
    uint8_t seen[NUM_CELLS];
    memset(seen, 0, sizeof(seen));
    int count = 0;
    for (int w = 0; w < NUM_WINDOWS; w++) {
        const int16_t *cells = WINDOWS[w];
        int own = 0, empty_idx = -1, bad = 0;
        for (int k = 0; k < 5; k++) {
            int8_t v = b[cells[k]];
            if (v == tc) {
                own++;
            } else if (v == EMPTY) {
                empty_idx = cells[k];
            } else {
                bad = 1;
                break;
            }
        }
        if (bad || own != 4 || seen[empty_idx]) {
            continue;
        }
        seen[empty_idx] = 1;
        int r = empty_idx / BOARD_SIZE, c = empty_idx % BOARD_SIZE;
        b[empty_idx] = tc;
        int win = (tc == BLACK) ? is_exact_five(b, r, c, BLACK) : is_five_or_more(b, r, c, WHITE);
        b[empty_idx] = EMPTY;
        if (win) {
            if (count < max_out) {
                out[count] = empty_idx;
            }
            count++;
        }
    }
    return count;
}

/* 4를 만드는 후보 칸: 상대 돌 없이 자기 돌 3개 + 빈칸 2개인 5칸 창의 빈칸 (중복 제거) */
static int collect_four_candidates(const int8_t *b, int8_t tc, int32_t *out) {
    init_windows();
    uint8_t seen[NUM_CELLS];
    memset(seen, 0, sizeof(seen));
    int n = 0;
    for (int w = 0; w < NUM_WINDOWS; w++) {
        const int16_t *cells = WINDOWS[w];
        int own = 0, other = 0;
        for (int k = 0; k < 5; k++) {
            int8_t v = b[cells[k]];
            if (v == tc) {
                own++;
            } else if (v != EMPTY) {
                other = 1;
                break;
            }
        }
        if (other || own != 3) {
            continue;
        }
        for (int k = 0; k < 5; k++) {
            int idx = cells[k];
            if (b[idx] == EMPTY && !seen[idx]) {
                seen[idx] = 1;
                out[n++] = idx;
            }
        }
    }
    return n;
}

/* 방금 둔 돌 m을 지나는 4방향 ±4 범위에서만 tc의 5목 자리를 찾습니다.
 * 전제: m을 두기 전 tc에게 5목 자리가 없었음 (새 5목 자리는 반드시 m을 지나는 선 위에 생김). */
static int local_win_spots(int8_t *b, int8_t tc, int m, int32_t *out, int max_out) {
    int r0 = m / BOARD_SIZE, c0 = m % BOARD_SIZE;
    int count = 0;
    for (int d = 0; d < 4; d++) {
        for (int k = -4; k <= 4; k++) {
            if (k == 0) {
                continue;
            }
            int r = r0 + k * DR[d], c = c0 + k * DC[d];
            if (r < 0 || r >= BOARD_SIZE || c < 0 || c >= BOARD_SIZE) {
                continue;
            }
            int idx = r * BOARD_SIZE + c;
            if (b[idx] != EMPTY) {
                continue;
            }
            b[idx] = tc;
            int win = (tc == BLACK) ? is_exact_five(b, r, c, BLACK) : is_five_or_more(b, r, c, WHITE);
            b[idx] = EMPTY;
            if (win) {
                if (count < max_out) {
                    out[count] = idx;
                }
                count++;
            }
        }
    }
    return count;
}

/* VCF 재귀 탐색. 전제: 공격측(att)·수비측 모두 즉시 5목 자리가 없음.
 * 반환: 이기는 첫 수(>=0) 또는 -1. 수비측이 막으면서 4를 만드는 반격 수순은 보수적으로 실패 처리합니다. */
static int vcf_search(int8_t *b, int8_t att, int depth, int *budget) {
    if (depth <= 0 || *budget <= 0) {
        return -1;
    }
    int8_t def = (int8_t)(-att);
    int32_t cands[NUM_CELLS];
    int nc = collect_four_candidates(b, att, cands);
    int32_t spots[8];
    for (int i = 0; i < nc; i++) {
        if (--(*budget) <= 0) {
            return -1;
        }
        int m = cands[i];
        int r = m / BOARD_SIZE, c = m % BOARD_SIZE;
        b[m] = att;
        int ns = local_win_spots(b, att, m, spots, 8);
        if (ns == 0) {
            b[m] = EMPTY;
            continue;
        }
        if (att == BLACK) {
            b[m] = EMPTY;
            if (get_forbidden_reason_mut(b, r, c) != 0) {
                continue;
            }
            b[m] = att;
        }
        if (ns >= 2) {
            b[m] = EMPTY;
            return m;
        }
        int s = spots[0];
        int sr = s / BOARD_SIZE, sc = s % BOARD_SIZE;
        if (def == BLACK && get_forbidden_reason_mut(b, sr, sc) != 0) {
            b[m] = EMPTY;
            return m; /* 흑이 금수 자리라 막을 수 없음 */
        }
        b[s] = def;
        int32_t dspots[2];
        int found = -1;
        if (local_win_spots(b, def, s, dspots, 2) == 0) {
            if (vcf_search(b, att, depth - 1, budget) >= 0) {
                found = m;
            }
        }
        b[s] = EMPTY;
        b[m] = EMPTY;
        if (found >= 0) {
            return found;
        }
    }
    return -1;
}

/* ---------------- VCT (4·열린 3 위협 연속 필승) ----------------
 * att_win : 공격측 차례. 이기는 첫 수(>=0) 또는 -1
 * def_lose: 수비측 차례. 모든 수비가 지면 1
 * 수비 후보 = 공격측 필승 생성수 M(두면 5목 자리 2곳 이상) ∪ 각 M의 5목 자리 ∪ 수비측의 모든 4 (반격)
 * 그 외의 수비수는 M 중 하나가 그대로 남아 공격측이 열린 4로 이기므로 생략해도 건전(sound)합니다.
 * 예산 소진 시 보수적으로 "필승 아님"을 반환합니다. */
#define TAC_VCT_WIN 5

static int vct_budget_left;

static inline int legal_for(int8_t *b, int8_t color, int idx) {
    if (b[idx] != EMPTY) {
        return 0;
    }
    if (color == BLACK && get_forbidden_reason_mut(b, idx / BOARD_SIZE, idx % BOARD_SIZE) != 0) {
        return 0;
    }
    return 1;
}

/* att의 필승 생성수(열린 4 등, 두면 5목 자리 2곳 이상, 합법) 목록. 전제: att에게 현재 5목 자리 없음 */
static int collect_win_makers(int8_t *b, int8_t att, int32_t *out) {
    int32_t cands[NUM_CELLS];
    int nc = collect_four_candidates(b, att, cands);
    int32_t sp[4];
    int n = 0;
    for (int i = 0; i < nc; i++) {
        int m = cands[i];
        b[m] = att;
        int ns = local_win_spots(b, att, m, sp, 4);
        b[m] = EMPTY;
        if (ns >= 2 && legal_for(b, att, m)) {
            out[n++] = m;
        }
    }
    return n;
}

/* 3을 만드는 후보 칸: 상대 돌 없이 자기 돌 2개 + 빈칸 3개인 5칸 창의 빈칸 */
static int collect_three_candidates(const int8_t *b, int8_t tc, int32_t *out, uint8_t *seen) {
    int n = 0;
    for (int w = 0; w < NUM_WINDOWS; w++) {
        const int16_t *cells = WINDOWS[w];
        int own = 0, other = 0;
        for (int k = 0; k < 5; k++) {
            int8_t v = b[cells[k]];
            if (v == tc) {
                own++;
            } else if (v != EMPTY) {
                other = 1;
                break;
            }
        }
        if (other || own != 2) {
            continue;
        }
        for (int k = 0; k < 5; k++) {
            int idx = cells[k];
            if (b[idx] == EMPTY && !seen[idx]) {
                seen[idx] = 1;
                out[n++] = idx;
            }
        }
    }
    return n;
}

static int vct_def_lose(int8_t *b, int8_t att, int depth);

static int vct_att_win(int8_t *b, int8_t att, int depth) {
    if (--vct_budget_left <= 0) {
        return -1;
    }
    int8_t def = (int8_t)(-att);
    int32_t sp[4];
    if (collect_win_spots(b, att, sp, 1) > 0) {
        return sp[0];
    }
    int nd = collect_win_spots(b, def, sp, 4);
    if (nd >= 2) {
        return -1;
    }
    if (nd == 1) {
        int t = sp[0];
        if (!legal_for(b, att, t)) {
            return -1;
        }
        b[t] = att;
        int r = vct_def_lose(b, att, depth - 1);
        b[t] = EMPTY;
        return r ? t : -1;
    }
    if (depth <= 0) {
        return -1;
    }
    int32_t cands[NUM_CELLS];
    uint8_t seen[NUM_CELLS];
    int n4 = collect_four_candidates(b, att, cands);
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < n4; i++) {
        seen[cands[i]] = 1;
    }
    int n = n4 + collect_three_candidates(b, att, cands + n4, seen);
    for (int i = 0; i < n; i++) {
        int m = cands[i];
        if (!legal_for(b, att, m)) {
            continue;
        }
        b[m] = att;
        int r = vct_def_lose(b, att, depth - 1);
        b[m] = EMPTY;
        if (r) {
            return m;
        }
        if (vct_budget_left <= 0) {
            return -1;
        }
    }
    return -1;
}

static int vct_def_lose(int8_t *b, int8_t att, int depth) {
    if (--vct_budget_left <= 0) {
        return 0;
    }
    int8_t def = (int8_t)(-att);
    int32_t sp[4];
    if (collect_win_spots(b, def, sp, 1) > 0) {
        return 0; /* 수비측 즉승 */
    }
    int na = collect_win_spots(b, att, sp, 4);
    if (na >= 2) {
        return 1;
    }
    if (na == 1) {
        int s = sp[0];
        if (!legal_for(b, def, s)) {
            return 1; /* 흑 금수라 막을 수 없음 */
        }
        b[s] = def;
        int r = vct_att_win(b, att, depth) >= 0;
        b[s] = EMPTY;
        return r;
    }
    /* 열린 3 등: 공격측 필승 생성수가 있어야 위협 */
    int32_t makers[NUM_CELLS];
    int nm = collect_win_makers(b, att, makers);
    if (nm == 0) {
        return 0;
    }
    uint8_t tried[NUM_CELLS];
    memset(tried, 0, sizeof(tried));
    int32_t defs[NUM_CELLS];
    int nd = 0;
    for (int i = 0; i < nm; i++) {
        int w = makers[i];
        if (!tried[w]) {
            tried[w] = 1;
            defs[nd++] = w;
        }
        b[w] = att;
        int32_t ws[8];
        int nws = local_win_spots(b, att, w, ws, 8);
        b[w] = EMPTY;
        for (int k = 0; k < nws && k < 8; k++) {
            if (!tried[ws[k]]) {
                tried[ws[k]] = 1;
                defs[nd++] = ws[k];
            }
        }
    }
    /* 반격 4 */
    int32_t c4[NUM_CELLS];
    int n4 = collect_four_candidates(b, def, c4);
    for (int i = 0; i < n4; i++) {
        int c = c4[i];
        if (tried[c]) {
            continue;
        }
        b[c] = def;
        int real_four = local_win_spots(b, def, c, sp, 1) > 0;
        b[c] = EMPTY;
        if (real_four) {
            tried[c] = 1;
            defs[nd++] = c;
        }
    }
    for (int i = 0; i < nd; i++) {
        int c = defs[i];
        if (!legal_for(b, def, c)) {
            continue;
        }
        b[c] = def;
        int r = vct_att_win(b, att, depth);
        b[c] = EMPTY;
        if (r < 0) {
            return 0; /* 수비 성공 (또는 예산 소진: 보수적) */
        }
    }
    return 1;
}

/* 현재 차례(player)의 전술 상태를 판정합니다.
 *   TAC_WIN_NOW : out_moves = 즉시 5목 자리들
 *   TAC_FORCED  : out_moves[0] = 상대 5목을 막는 유일한 자리
 *   TAC_LOSE    : 상대 5목 자리 2곳 이상 또는 막을 자리가 흑 금수 (out = 상대 5목 자리들)
 *   TAC_VCF_WIN : out_moves[0] = VCF 첫 수 (vcf_depth > 0 일 때만)
 *   TAC_VCT_WIN : out_moves[0] = VCT 첫 수 (vct_depth > 0 일 때만, 공격 수 기준 깊이)
 * 반환값 = 상태 코드, *n_out = out_moves 개수 */
int renju_tactics(const int8_t *board_in, int player, int vcf_depth, int vcf_budget,
                  int vct_depth, int vct_budget, int32_t *out_moves, int32_t *n_out) {
    int8_t b[NUM_CELLS];
    memcpy(b, board_in, NUM_CELLS);
    int8_t me = (int8_t)player;
    int8_t opp = (int8_t)(-player);
    *n_out = 0;

    int32_t spots[NUM_CELLS];
    int nw = collect_win_spots(b, me, spots, NUM_CELLS);
    if (nw > 0) {
        for (int i = 0; i < nw; i++) {
            out_moves[i] = spots[i];
        }
        *n_out = nw;
        return TAC_WIN_NOW;
    }
    int no = collect_win_spots(b, opp, spots, NUM_CELLS);
    if (no >= 2) {
        for (int i = 0; i < no; i++) {
            out_moves[i] = spots[i];
        }
        *n_out = no;
        return TAC_LOSE;
    }
    if (no == 1) {
        int s = spots[0];
        out_moves[0] = s;
        *n_out = 1;
        if (me == BLACK && get_forbidden_reason_mut(b, s / BOARD_SIZE, s % BOARD_SIZE) != 0) {
            return TAC_LOSE;
        }
        return TAC_FORCED;
    }
    if (vcf_depth > 0) {
        int budget = vcf_budget;
        int m = vcf_search(b, me, vcf_depth, &budget);
        if (m >= 0) {
            out_moves[0] = m;
            *n_out = 1;
            return TAC_VCF_WIN;
        }
    }
    if (vct_depth > 0) {
        init_windows();
        vct_budget_left = vct_budget;
        int m = vct_att_win(b, me, vct_depth);
        if (m >= 0) {
            out_moves[0] = m;
            *n_out = 1;
            return TAC_VCT_WIN;
        }
    }
    return TAC_NONE;
}
