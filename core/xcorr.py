# core/xcorr.py
# 가중치 없는 상호상관 (unweighted cross-correlation)
# ─────────────────────────────────────────────────────────────────────────────
# GCC-PHAT 과 같은 출력 형식(fftshift, lag=0 이 중앙)을 써서 core/estimator.estimate()
# 를 그대로 재사용한다.
#
# GCC-PHAT 과의 차이:
#   GCC-PHAT : G(f) / |G(f)|  → 모든 주파수에 같은 가중치 (위상만 사용)
#   이 함수  : G(f) 그대로     → 에너지가 큰 주파수가 결과를 결정
#
# 왜 필요한가 (실제 카혼 녹음 분석 결과):
#   표준 카혼 2-mic 녹음에서 뒷면(사운드홀) 채널은 에너지 대부분이 150 Hz 미만.
#   GCC-PHAT 은 신호가 거의 없는 고역 bin 에도 같은 가중치를 주어 추정이 흩어졌다.
#   합산 시 상쇄가 실제로 일어나는 곳도 두 채널이 함께 큰 저역이므로,
#   에너지 가중 기준이 이 신호에는 더 적합할 수 있다.
#
# 성질: Σ(x1 + p·x2(n+τ))² = E1 + E2 + 2p·r12(τ)  (r12 = 이 함수의 상관)
#   → |r12| 최대가 되는 (τ, p) = 두 채널 합산 에너지가 최대가 되는 지연·극성
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np

import config


def xcorr(
    x1: np.ndarray,
    x2: np.ndarray,
    fft_size: int | None = None,
    max_lag: int = config.MAX_SEARCH_SAMPLES,
    normalize: bool = True,
) -> np.ndarray:
    """가중치 없는 상호상관. 반환 형식은 gcc_phat() 과 동일 (corr[fft_size//2 + d] = lag d).

    normalize=True 이면 sqrt(E1·E2) 로 나눠 −1~1 범위 (confidence 를 비교 가능한 값으로).
    부호 관례: lag > 0 → ch2 가 ch1 보다 늦음 (gcc_phat 과 동일).
    """
    if len(x1) != len(x2):
        raise ValueError(f"x1({len(x1)})과 x2({len(x2)})의 길이가 다릅니다.")
    n = len(x1)
    min_size = n + max_lag
    if fft_size is None:
        fft_size = int(2 ** np.ceil(np.log2(min_size)))
    elif fft_size < min_size:
        raise ValueError(f"fft_size={fft_size} < 신호 길이 {n} + 최대 lag {max_lag}")
    X1 = np.fft.rfft(x1, n=fft_size)
    X2 = np.fft.rfft(x2, n=fft_size)
    corr = np.fft.fftshift(np.fft.irfft(np.conj(X1) * X2, n=fft_size))
    if normalize:
        den = np.sqrt(np.sum(x1 ** 2) * np.sum(x2 ** 2))
        corr = corr / den if den > 0 else corr * 0.0
    return corr
