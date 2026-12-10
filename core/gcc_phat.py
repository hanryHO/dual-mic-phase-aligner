# core/gcc_phat.py
# GCC-PHAT (Generalized Cross-Correlation with Phase Transform)
# ─────────────────────────────────────────────────────────────────────────────
# 알고리즘 개요:
#   1. 두 신호의 FFT를 계산한다. (선형 상관이 되도록 zero-padding — 아래 참고)
#   2. Cross-spectrum: G(f) = conj(X1(f)) · X2(f)
#   3. PHAT 정규화: G_phat(f) = G(f) / (|G(f)| + eps)
#      → 크기를 제거하고 위상 정보만 남김으로써 피크를 날카롭게 만든다.
#   4. IFFT → 시간 영역 GCC-PHAT correlation
#   5. fftshift → lag=0 이 배열 중앙(fft_size//2)에 위치하도록 이동
#
# FFT 크기와 zero-padding:
#   FFT로 계산한 상관은 원형(circular) 상관이다. 신호 끝부분이 반대편 lag로
#   넘어와 섞이지 않게 하려면 fft_size ≥ n + max_lag 이어야 한다.
#   (n = 신호 길이, max_lag = 탐색할 최대 지연 = MAX_SEARCH_SAMPLES)
#   → 이 조건을 만족하면 lag ∈ [-max_lag, +max_lag] 구간은 선형 상관과 같다.
#
# 반환 배열 인덱스 해석:
#   center = fft_size // 2
#   corr[center + d] → lag = d 샘플
#   → estimator에서 argmax - center 로 delay_samples를 계산한다.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np

import config


def gcc_phat(
    x1: np.ndarray,
    x2: np.ndarray,
    fft_size: int | None = None,
    max_lag: int = config.MAX_SEARCH_SAMPLES,
    eps: float = 1e-10,
) -> np.ndarray:
    """두 신호의 GCC-PHAT correlation을 계산한다.

    Parameters
    ----------
    x1       : (N,) float64 — 기준 채널 (ch1).
    x2       : (N,) float64 — 비교 채널 (ch2).
    fft_size : FFT 크기. None이면 (N + max_lag) 이상의 최소 2의 거듭제곱을 사용한다.
    max_lag  : 원형 상관의 겹침 없이 구해야 하는 최대 lag (샘플).
               기본값 config.MAX_SEARCH_SAMPLES (144).
    eps      : PHAT 정규화 수치 안정성을 위한 소량. 기본값 1e-10.

    Returns
    -------
    corr : (fft_size,) float64
           fftshift 적용 — corr[fft_size//2 + d] 가 lag=d 에 해당.
           lag=0 (지연 없음) 이 배열 정중앙에 위치한다.

    Raises
    ------
    ValueError : x1, x2 길이가 다를 때.
    ValueError : fft_size < N + max_lag 일 때.
                 (N보다 작으면 신호가 잘리고, N + max_lag보다 작으면
                  탐색 구간에 원형 겹침이 섞인다.)
    """
    if len(x1) != len(x2):
        raise ValueError(
            f"x1({len(x1)})과 x2({len(x2)})의 길이가 다릅니다."
        )

    n = len(x1)
    min_size = n + max_lag

    if fft_size is None:
        # (n + max_lag) 이상의 최소 2의 거듭제곱
        fft_size = int(2 ** np.ceil(np.log2(min_size)))
    elif fft_size < min_size:
        raise ValueError(
            f"fft_size={fft_size}가 너무 작습니다. "
            f"신호 길이 {n} + 최대 lag {max_lag} = {min_size} 이상이어야 합니다. "
            f"(작으면 신호가 잘리거나 원형 상관의 겹침이 탐색 구간에 섞입니다.)"
        )

    # ── 1. FFT (n < fft_size 이므로 뒤쪽이 0으로 채워짐) ─────────────────────
    X1 = np.fft.rfft(x1, n=fft_size)   # (fft_size//2 + 1,) complex128
    X2 = np.fft.rfft(x2, n=fft_size)

    # ── 2. Cross-spectrum ────────────────────────────────────────────────────
    # G(f) = X1*(f) · X2(f)
    # 부호 관례: delay_samples > 0 → ch2가 ch1보다 늦음
    # x2(n) = x1(n - d) → X2(f) = X1(f)·e^{-j2πfd}
    # G = X1* · X2 = |X1|²·e^{-j2πfd}
    # IFFT → δ(n - d)  : peak이 lag=+d 에 위치 ✓
    G = np.conj(X1) * X2

    # ── 3. PHAT 정규화 ───────────────────────────────────────────────────────
    G_phat = G / (np.abs(G) + eps)     # 크기 제거, 위상만 보존

    # ── 4. IFFT → 실수 배열 ──────────────────────────────────────────────────
    corr_raw = np.fft.irfft(G_phat, n=fft_size)   # (fft_size,) float64

    # ── 5. fftshift: lag=0 → 중앙 ────────────────────────────────────────────
    corr = np.fft.fftshift(corr_raw)

    return corr
