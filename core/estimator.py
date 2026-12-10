# core/estimator.py
# GCC-PHAT correlation → delay_samples / polarity / confidence 추출
# ─────────────────────────────────────────────────────────────────────────────
# 입력: gcc_phat()가 반환한 (fft_size,) correlation 배열
#
# 탐색 범위 제한:
#   MAX_SEARCH_SAMPLES = 144 (±3 ms @ 48 kHz)
#   correlation 배열 중앙 ± 144 샘플 구간만 argmax 탐색
#   → 범위 밖의 노이즈 피크로 인한 오탐 방지
#
# polarity 추정:
#   peak_value > 0  → 두 신호 동위상  → polarity = +1
#   peak_value < 0  → 두 신호 역위상  → polarity = -1
#   (이상적인 합성 신호에서는 |peak_value| ≈ 1,
#    실제 녹음처럼 두 채널이 완전히 같지 않으면 1보다 작아진다)
#
# confidence:
#   |peak_value| (0 이상, 이상적 조건에서 ≈ 1.0)
#
# 추가 표시:
#   valid       : False 이면 추정 불가 (무음 입력 등으로 correlation 이 전부 0 / NaN)
#   at_boundary : peak 가 탐색 범위 끝(±max_search)에 있음
#                 → 실제 지연이 범위 밖일 가능성. 결과를 믿으면 안 됨
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import config

# 반환 타입을 명확히 하기 위한 dataclass
from dataclasses import dataclass


@dataclass
class EstimatorResult:
    """estimate() 반환값.

    Attributes
    ----------
    delay_samples : int
        부호 관례: > 0 → ch2가 ch1보다 늦음, < 0 → ch2가 빠름.
    polarity      : int
        +1 (동위상) 또는 -1 (역위상).
    confidence    : float
        GCC-PHAT peak 값. 이상적 조건에서 ≈ 1.0.
        신호 품질이 나쁠수록 낮아진다.
    """
    delay_samples: int
    polarity: int
    confidence: float
    valid: bool = True          # False → 추정 불가 (무음 등). delay/polarity 값을 쓰면 안 됨
    at_boundary: bool = False   # True  → peak 가 탐색 범위 끝. 실제 지연이 범위 밖일 수 있음


def estimate(
    corr: np.ndarray,
    max_search_samples: int = config.MAX_SEARCH_SAMPLES,
) -> EstimatorResult:
    """GCC-PHAT correlation 배열에서 delay / polarity / confidence 를 추출한다.

    Parameters
    ----------
    corr              : (fft_size,) float64 — gcc_phat() 반환값 (fftshift 적용됨).
    max_search_samples: 탐색 반경 (샘플). 기본값 config.MAX_SEARCH_SAMPLES (144).
                        lag ∈ [-max_search_samples, +max_search_samples] 구간만 탐색.

    Returns
    -------
    EstimatorResult

    Raises
    ------
    ValueError : corr 길이가 2 * max_search_samples + 1 보다 짧을 때.
    """
    fft_size = len(corr)
    center = fft_size // 2

    # ── 탐색 구간 경계 검사 ──────────────────────────────────────────────────
    if fft_size < 2 * max_search_samples + 1:
        raise ValueError(
            f"corr 길이({fft_size})가 탐색 범위(2×{max_search_samples}+1="
            f"{2*max_search_samples+1})보다 짧습니다."
        )

    # ── 탐색 구간 슬라이스 ───────────────────────────────────────────────────
    lo = center - max_search_samples   # 포함
    hi = center + max_search_samples   # 포함 (hi+1 까지 슬라이스)
    search_window = corr[lo : hi + 1]  # (2 * max_search_samples + 1,)

    # ── 절댓값 최대 위치 → polarity도 함께 결정 ─────────────────────────────
    # 절댓값 argmax를 쓰는 이유:
    #   역위상 신호는 peak_value < 0 → 단순 argmax면 양의 노이즈 피크를 잡을 수 있음.
    abs_idx = int(np.argmax(np.abs(search_window)))
    peak_value = float(search_window[abs_idx])

    # 탐색 창 내 상대 인덱스 → lag (delay_samples)
    delay_samples = abs_idx - max_search_samples   # 중앙(max_search_samples)이 lag=0

    # polarity: peak 부호로 결정
    polarity = +1 if peak_value >= 0 else -1

    # confidence: 절댓값 peak
    confidence = abs(peak_value)

    # 추정 가능 여부 / 범위 끝 여부 (값은 그대로 두고 표시만)
    valid = bool(np.isfinite(peak_value)) and confidence > 0.0
    at_boundary = valid and abs(delay_samples) == max_search_samples

    return EstimatorResult(
        delay_samples=delay_samples,
        polarity=polarity,
        confidence=confidence,
        valid=valid,
        at_boundary=at_boundary,
    )


def estimate_nearest(
    corr: np.ndarray,
    max_search_samples: int = config.MAX_SEARCH_SAMPLES,
    rel_threshold: float = 0.9,
) -> EstimatorResult:
    """여러 후보 peak 중 lag 0 에 가장 가까운 것을 고르는 추정.

    배경: 카혼 뒷면처럼 좁은 저역 대역이 지배하는 신호는 상관이 공명 주기마다 반복되어
          |peak| 가 거의 같은 후보가 여러 개 생긴다 (반 주기마다 극성이 바뀐 후보).
    규칙: 탐색 구간에서 |corr| 의 국소 최대값 중 전역 최대의 rel_threshold 배 이상인 것을
          후보로 두고, |lag| 가 가장 작은 후보를 고른다 (같으면 |peak| 가 큰 쪽).
          → "두 마이크가 음원에서 비슷한 거리" 라는 전제를 쓰는 규칙.
    반환 confidence 는 고른 후보의 |peak|. 후보가 1개면 estimate() 와 같은 결과.
    """
    base = estimate(corr, max_search_samples)
    if not base.valid:
        return base
    center = len(corr) // 2
    win = corr[center - max_search_samples: center + max_search_samples + 1]
    a = np.abs(win)
    gmax = a.max()
    # 국소 최대 (양 끝 포함)
    left = np.r_[-np.inf, a[:-1]]
    right = np.r_[a[1:], -np.inf]
    cand = np.where((a >= left) & (a >= right) & (a >= rel_threshold * gmax))[0]
    lags = cand - max_search_samples
    order = np.lexsort((-a[cand], np.abs(lags)))
    k = cand[order[0]]
    lag = int(k - max_search_samples)
    val = float(win[k])
    return EstimatorResult(
        delay_samples=lag,
        polarity=+1 if val >= 0 else -1,
        confidence=abs(val),
        valid=True,
        at_boundary=abs(lag) == max_search_samples,
    )
