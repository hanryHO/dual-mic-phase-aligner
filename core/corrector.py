# core/corrector.py
# 추정된 delay / polarity를 ch2에 적용해 ch1과 정렬한다.
# ─────────────────────────────────────────────────────────────────────────────
# 보정 원리 (부호 관례):
#
#   delay_samples > 0  →  ch2가 ch1보다 d샘플 늦음
#                         → ch2를 d샘플 앞당겨야(왼쪽 이동) ch1과 맞는다
#                         → apply_integer_delay(ch2, -d)
#
#   delay_samples < 0  →  ch2가 ch1보다 |d|샘플 빠름
#                         → ch2를 |d|샘플 늦춰야(오른쪽 이동) ch1과 맞는다
#                         → apply_integer_delay(ch2, -d)  (d < 0이므로 -d > 0)
#
#   즉 어느 경우든: apply_integer_delay(ch2, -delay_samples)
#
#   polarity = -1  →  ch2 부호 반전: ch2 * (-1)
#
# 경계 처리 (trim_edges):
#   이동하면 한쪽 끝에만 |d|개의 0이 생긴다.
#     d > 0 : ch2를 왼쪽으로 이동 → 뒤쪽 d 샘플이 0   → 유효 구간 [0, N-d)
#     d < 0 : ch2를 오른쪽으로 이동 → 앞쪽 |d| 샘플이 0 → 유효 구간 [|d|, N)
#   trim_edges=True 이면 이 0 구간만 잘라낸다. 결과 길이 = N - |d|.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np

from .estimator import EstimatorResult
from .shift import apply_integer_delay, apply_polarity


def valid_slice(n: int, delay_samples: int) -> slice:
    """보정 후 0으로 채워지지 않은(유효한) 구간을 slice로 반환한다.

    Parameters
    ----------
    n             : 신호 길이 (샘플).
    delay_samples : 추정된 지연 (부호 관례: > 0 → ch2가 늦음).

    Returns
    -------
    slice — 길이 n - |delay_samples|

    Raises
    ------
    ValueError : |delay_samples| >= n 이라 유효 구간이 없을 때.
    """
    d = int(delay_samples)
    if abs(d) >= n:
        raise ValueError(
            f"|delay_samples|={abs(d)}가 신호 길이 {n} 이상이라 유효 구간이 없습니다."
        )
    if d > 0:
        return slice(0, n - d)      # 뒤쪽 d 샘플이 0
    if d < 0:
        return slice(-d, n)         # 앞쪽 |d| 샘플이 0
    return slice(0, n)


def correct(
    ch2: np.ndarray,
    result: EstimatorResult,
    trim_edges: bool = False,
) -> np.ndarray:
    """추정 결과를 ch2에 적용해 ch1과 정렬된 신호를 반환한다.

    Parameters
    ----------
    ch2         : (N,) float64 — 보정 전 ch2 원본 신호.
    result      : EstimatorResult — estimate()가 반환한 추정 결과.
    trim_edges  : True이면 이동으로 생긴 0 구간(한쪽 끝 |d| 샘플)을 제거한다.
                  결과 길이 = N - |delay_samples|.
                  False(기본값)이면 원본 길이(N) 유지.

    Returns
    -------
    ch2_corrected : (N,) 또는 (N - |d|,) float64

    Notes
    -----
    ch1은 건드리지 않는다.  ch2만 보정한다.
    trim_edges=True를 쓸 경우 ch1도 같은 구간을 잘라내야 두 채널이 맞는다.
    → correct_pair() 를 사용하면 ch1/ch2 동시에 처리한다.
    """
    d = result.delay_samples
    pol = result.polarity

    # ── 시간 보정: ch2를 -d 만큼 이동 ───────────────────────────────────────
    ch2_shifted = apply_integer_delay(ch2, -d)

    # ── 극성 보정 ────────────────────────────────────────────────────────────
    ch2_corrected = apply_polarity(ch2_shifted, pol)

    # ── 0 구간 제거 (선택) ───────────────────────────────────────────────────
    if trim_edges:
        ch2_corrected = ch2_corrected[valid_slice(len(ch2_corrected), d)]

    return ch2_corrected


def correct_pair(
    ch1: np.ndarray,
    ch2: np.ndarray,
    result: EstimatorResult,
    trim_edges: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """ch1 / ch2 쌍에 보정을 적용한다.

    ch1은 시간 이동 없이 그대로 반환한다 (기준 채널).
    ch2에만 -delay_samples 이동 + polarity 적용.
    trim_edges=True 이면 두 채널 모두 같은 유효 구간만 남겨 길이를 맞춘다.

    Parameters
    ----------
    ch1, ch2    : (N,) float64
    result      : EstimatorResult
    trim_edges  : True이면 ch2의 0 구간(한쪽 끝 |d| 샘플)과
                  같은 위치를 두 채널에서 제거.

    Returns
    -------
    (ch1_out, ch2_out) : 둘 다 (N,) 또는 (N - |d|,)
    """
    if len(ch1) != len(ch2):
        raise ValueError(f"ch1({len(ch1)})과 ch2({len(ch2)})의 길이가 다릅니다.")

    ch2_out = correct(ch2, result, trim_edges=False)  # 먼저 이동+극성

    if trim_edges:
        s = valid_slice(len(ch1), result.delay_samples)
        return ch1[s].copy(), ch2_out[s]

    return ch1.copy(), ch2_out
