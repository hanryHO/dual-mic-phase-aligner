"""공통 신호처리 도구: STFT, 타격(onset) 검출, 1/3옥타브 밴드 마스크, 타격별 교차 스펙트럼.

입력 신호 표기
    f : 앞면 마이크 (front)
    b : 뒷면 마이크 (back, 사운드홀 쪽)
    segs : 같은 마이크 배치에서 녹음한 테이크 목록 [(f, b, sr), ...]
"""
import numpy as np
from scipy.signal import find_peaks

NFFT_R = 16384      # 판정·통계용 STFT 크기
NFFT_H = 8192       # 타격 하나를 분석할 때 쓰는 FFT 크기
PRE_S = 0.005       # 타격 분석 창: 타격 5 ms 앞부터
POST_S = 0.150      #               타격 150 ms 뒤까지
CLIP = 32766 / 32768  # 이 값 이상이면 클리핑된 타격으로 보고 제외

# 판정에 쓰는 1/3옥타브 밴드 중심 주파수 (Hz)
BANDS = [40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000]


def shift(x, d):
    """정수 샘플 이동. d > 0 이면 d 샘플 앞당기고, d < 0 이면 |d| 샘플 늦춘다 (빈 곳은 0)."""
    if d >= 0:
        return np.r_[x[d:], np.zeros(d)]
    return np.r_[np.zeros(-d), x[:d]]


def stft(x, n=NFFT_R):
    """Hann 창, 50 % 겹침 STFT. 반환: (프레임 수, n//2 + 1) 복소 배열."""
    window = np.hanning(n)
    hop = n // 2
    return np.array([np.fft.rfft(x[s:s + n] * window) for s in range(0, len(x) - n + 1, hop)])


def band_masks(freqs):
    """BANDS 각 밴드(중심 × 2^±1/6)에 속하는 주파수 bin 마스크 목록."""
    return [(freqs >= fc / 2 ** (1 / 6)) & (freqs < fc * 2 ** (1 / 6)) for fc in BANDS]


def detect_onsets(f, b, sr):
    """두 채널 절댓값 합의 2 ms 이동평균 포락선에서 타격 시작 샘플 위치를 찾는다.

    1) 포락선 최대값의 5 % 이상이고 서로 80 ms 이상 떨어진 피크를 찾고
    2) 각 피크에서 거꾸로 내려가 피크 높이의 20 % 아래로 떨어지는 지점을 시작점으로 잡는다.
    3) 시작점끼리 50 ms 안쪽이면 앞의 것만 남긴다.
    """
    x = np.abs(f) + np.abs(b)
    w = int(.002 * sr)
    env = np.convolve(x, np.ones(w) / w, "same")
    peaks, _ = find_peaks(env, height=env.max() * 0.05, distance=int(.08 * sr))

    onsets = []
    for p in peaks:
        q = p
        while q > 0 and env[q] > 0.2 * env[p]:
            q -= 1
        onsets.append(q)

    min_gap = int(.05 * sr)
    return [o for i, o in enumerate(onsets) if i == 0 or o - onsets[i - 1] > min_gap]


def hit_spectra(segs):
    """타격마다 짧은 창을 잘라 정규화한 교차 스펙트럼과 자기 스펙트럼을 모은다.

    반환 dict
        G  : (타격 수, NFFT_H//2+1) conj(F)·B / sqrt(E_f·E_b)
        P1 : 앞면 자기 스펙트럼 / E_f
        P2 : 뒷면 자기 스펙트럼 / E_b
        sr : 샘플레이트
    클리핑된 타격과 파일 경계에 걸린 타격은 건너뛴다.
    """
    G, P1, P2 = [], [], []
    for f, b, sr in segs:
        n_pre, n_post = int(PRE_S * sr), int(POST_S * sr)
        window = np.hanning(n_pre + n_post)
        for onset in detect_onsets(f, b, sr):
            start = onset - n_pre
            if start < 0 or start + n_pre + n_post > len(f):
                continue
            seg_f = f[start:start + n_pre + n_post]
            seg_b = b[start:start + n_pre + n_post]
            if np.max(np.abs(seg_f)) >= CLIP or np.max(np.abs(seg_b)) >= CLIP:
                continue
            seg_f, seg_b = seg_f * window, seg_b * window
            energy_f, energy_b = np.sum(seg_f ** 2), np.sum(seg_b ** 2)
            if energy_f <= 0 or energy_b <= 0:
                continue
            X1, X2 = np.fft.rfft(seg_f, NFFT_H), np.fft.rfft(seg_b, NFFT_H)
            G.append(np.conj(X1) * X2 / np.sqrt(energy_f * energy_b))
            P1.append(np.abs(X1) ** 2 / energy_f)
            P2.append(np.abs(X2) ** 2 / energy_b)
    return dict(G=np.array(G), P1=np.array(P1), P2=np.array(P2), sr=segs[0][2])


def split_halves(segs):
    """각 테이크를 시간상 앞/뒤 절반으로 나눈다 → (앞 절반 목록, 뒤 절반 목록).

    교차 확인용. 테이크 단위로 나누면 입력 순서에 따라 한쪽에 저음 위주 테이크만
    몰릴 수 있어서, 모든 테이크를 각각 반으로 자른다.
    """
    first, second = [], []
    for f, b, sr in segs:
        m = len(f) // 2
        first.append((f[:m], b[:m], sr))
        second.append((f[m:], b[m:], sr))
    return first, second
