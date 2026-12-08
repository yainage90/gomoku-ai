/* PUCT 선택 C 구현: ZeroMCTSNode.select_action_idx의 NumPy 연산과 비트 단위로 동일한 결과를 냅니다.
 *
 * NumPy 의미론 재현:
 *   q = value_sums / visits (visits == 0 이면 0.0), float64
 *   u = float32(c_puct * prior) * (sqrt_total / (1.0 + visits)), float32 곱 후 float64 승격
 *   score = q + u, argmax는 첫 최대값
 * 컴파일: gcc -O3 -ffp-contract=off (FMA 축약 금지로 NumPy와 동일 반올림)
 */
#include <math.h>
#include <stdint.h>

int puct_select(const float* priors, const int32_t* visits, const double* value_sums,
                int n, int total_visits, double c_puct) {
    const float cp = (float)c_puct;
    const double sqrt_total = sqrt((double)(total_visits > 1 ? total_visits : 1));
    int best = 0;
    double best_score = -INFINITY;
    for (int i = 0; i < n; ++i) {
        const int32_t v = visits[i];
        const double q = v > 0 ? value_sums[i] / (double)v : 0.0;
        const float pu = cp * priors[i];
        const double u = (double)pu * (sqrt_total / (1.0 + (double)v));
        const double s = q + u;
        if (s != s) { /* NaN: np.argmax는 첫 NaN 인덱스를 반환 */
            return i;
        }
        if (i == 0 || s > best_score) {
            best_score = s;
            best = i;
        }
    }
    return best;
}
