# core/shift.py
# 정수 샘플 이동 / 극성 적용 — 보정(corrector)이 쓰는 기본 연산
# ─────────────────────────────────────────────────────────────────────────────
# 부호 관례:
#   delay_samples > 0  →  신호를 오른쪽으로 이동 (늦게 도착)
#   delay_samples < 0  →  신호를 왼쪽으로 이동 (일찍 도착)
# ─────────────────────────────────────────────────────────────────────────────

import numbers

import numpy as np


def apply_integer_delay(signal: np.ndarray, delay_samples: int) -> np.ndarray:
    """신호를 정수 샘플 단위로 지연(이동)시킨다.

    부호 관례:
        delay_samples > 0  →  신호를 오른쪽으로 이동 (늦게 도착)
        delay_samples < 0  →  신호를 왼쪽으로 이동 (일찍 도착)
        delay_samples = 0  →  원본 복사본 반환

    비어진 쪽은 0으로 채운다 (zero-pad). 원본 신호 길이는 유지된다.
      - delay_samples > 0 이면 앞쪽 d 샘플이 0
      - delay_samples < 0 이면 뒤쪽 |d| 샘플이 0

    Parameters
    ----------
    signal        : (N,) float64 원본 신호.
    delay_samples : 지연 샘플 수 (정수). 양수 = 늦음, 음수 = 빠름.

    Returns
    -------
    delayed : (N,) float64

    Raises
    ------
    TypeError : delay_samples가 정수가 아닐 때 (예: 2.5).
    """
    # bool은 int의 하위 타입이므로 명시적으로 제외
    if isinstance(delay_samples, bool) or not isinstance(delay_samples, numbers.Integral):
        raise TypeError(
            f"delay_samples={delay_samples!r} — 정수 샘플 지연만 지원합니다. "
            f"소수 지연(fractional delay)은 지원하지 않습니다."
        )
    delay_samples = int(delay_samples)

    n = len(signal)
    delayed = np.zeros(n, dtype=np.float64)

    if delay_samples == 0:
        return np.asarray(signal, dtype=np.float64).copy()
    elif delay_samples > 0:
        # 오른쪽 이동: 앞에 delay_samples 만큼 0이 붙음
        d = min(delay_samples, n)
        delayed[d:] = signal[: n - d]
    else:
        # 왼쪽 이동: 뒤에 |delay_samples| 만큼 0이 붙음
        d = min(-delay_samples, n)
        delayed[: n - d] = signal[d:]

    return delayed


def apply_polarity(signal: np.ndarray, polarity: int) -> np.ndarray:
    """신호에 극성(polarity)을 적용한다.

    Parameters
    ----------
    signal   : (N,) float64
    polarity : +1 (정극성, 원본 유지) 또는 -1 (반전).

    Returns
    -------
    result : (N,) float64

    Raises
    ------
    ValueError : polarity가 +1 또는 -1이 아닐 때.
    """
    if polarity not in (+1, -1):
        raise ValueError(f"polarity={polarity} — +1 또는 -1만 허용합니다.")
    return signal * polarity
