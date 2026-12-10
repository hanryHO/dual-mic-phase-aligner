"""이전 방식: FIR 위상 보정 + 2대역 지연 (오프라인, 비인과 필터).

최종 방식(allpass_aligner)은 이 모듈을 두 곳에서 쓴다.
    - stats(), band_energy() : 교차 스펙트럼 통계와 "보정 후 합산 에너지" 계산
    - fit(), apply()          : 이 방식으로 구한 위상을 올패스 최적화의 초기값으로 사용

동작
    1) 위상 보정: 타격별 교차 스펙트럼 위상(1/3옥타브 평활)을, 밴드 coherence γ² ≥ 0.3 인
       밴드에서만 제거하는 65536탭 FIR (선형 위상 → 지연이 생겨 비인과적으로 맞춰 씀)
    2) 2대역 지연: 100 Hz 아래(d1), 100–300 Hz(d2)에 따로 정수 지연, ±3 ms 안에서 탐색
    3) 보정 여부: 중요 대역(63–125 Hz) 이득 > 0.1 dB 이고 중요 대역 밖 변화 ≥ −이득

한계: 비인과 FIR이라 타격 앞에 저역 울림(pre-ringing)이 생기고 청음에서 들렸다.
      → 최종 방식에서 인과 올패스로 바꾼 이유.

점수 표기 (모든 모듈 공통, 단위 dB, 기준 = 보정 없이 앞면 + 뒷면 1:1 합산)
    pg : 중요 대역(63–125 Hz) 에너지 변화
    og : 중요 대역 밖(40–1000 Hz 나머지) 에너지 변화
    ew : 40–1000 Hz 전체 에너지 변화
    g  : 밴드별 변화 (BANDS 순서)
"""
import numpy as np
from scipy.signal import butter, sosfreqz, sosfiltfilt, fftconvolve

from core import common
from core.common import BANDS

PRIORITY = np.array([63 <= fc <= 125 for fc in BANDS])   # 중요 대역 마스크 (카혼 저음 대역)
PEQ_BANDS = [25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000]

GAMMA = 0.3         # 위상 보정을 걸 밴드 coherence 하한
FRAC = 1 / 3        # 위상 평활 폭 (옥타브)
F1, F2 = 100, 300   # 2대역 지연 경계 (Hz)
MIN_GAIN = 0.1      # 보정으로 인정할 중요 대역 최소 이득 (dB)
SEARCH_MS = 3.0     # 지연 탐색 범위 (± ms)
NTAP = 65536        # 위상 보정 FIR 길이
FMAX = 1300         # 통계에 쓰는 최고 주파수 (Hz)


def _smooth(x, freqs, frac):
    """주파수마다 ±frac/2 옥타브 구간 평균 (누적합으로 계산)."""
    out = np.empty_like(x)
    csum = np.r_[0, np.cumsum(x)]
    i0 = np.searchsorted(freqs, freqs / 2 ** (frac / 2))
    i1 = np.searchsorted(freqs, freqs * 2 ** (frac / 2), side="right")
    for i in range(len(freqs)):
        out[i] = x[i] if freqs[i] <= 0 else (csum[i1[i]] - csum[i0[i]]) / max(i1[i] - i0[i], 1)
    return out


def _lowpass_power(fc, freqs, sr):
    """4차 버터워스 저역통과를 sosfiltfilt(앞뒤 두 번)로 걸었을 때의 크기 응답 |H|²."""
    _, h = sosfreqz(butter(4, fc, "low", fs=sr, output="sos"), worN=freqs, fs=sr)
    return np.abs(h) ** 2


def stats(segs):
    """STFT로 모은 교차·자기 스펙트럼 통계 (FMAX 이하 bin만).

    반환 dict: sr, f(주파수), Sxx, Syy, Sxy, M(bin→밴드 행렬), H(타격 스펙트럼), e0(보정 전 밴드 에너지)
    """
    sr = segs[0][2]
    freqs = np.fft.rfftfreq(common.NFFT_R, 1 / sr)
    keep = freqs <= FMAX
    Sxx = Syy = Sxy = 0
    for f, b, _ in segs:
        F, B = common.stft(f)[:, keep], common.stft(b)[:, keep]
        Sxx = Sxx + (abs(F) ** 2).sum(0)
        Syy = Syy + (abs(B) ** 2).sum(0)
        Sxy = Sxy + (np.conj(F) * B).sum(0)
    f = freqs[keep]
    M = np.stack([((f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))).astype(float) for fc in BANDS], 1)
    S = dict(sr=sr, f=f, Sxx=Sxx, Syy=Syy, Sxy=Sxy, M=M, H=common.hit_spectra(segs))
    S["e0"] = band_energy(S, np.ones((1, len(f)), complex))[0]
    return S


def band_energy(S, G):
    """뒷면에 주파수 응답 G를 걸고 앞면과 합산했을 때의 밴드 에너지.

    |F + G·B|² = Sxx + Syy·|G|² + 2·Re(Sxy·G) 를 밴드별로 더한다.
    G: (후보 수, bin 수) → 반환 (후보 수, 밴드 수)
    """
    return (S["Sxx"][None] + S["Syy"][None] * np.abs(G) ** 2 + 2 * np.real(S["Sxy"][None] * G)) @ S["M"]


def _score(S, G):
    """후보 응답 G마다 (중요 대역 변화, 밖 변화) dB."""
    e = band_energy(S, G)
    e0 = S["e0"]
    pg = 10 * np.log10(e[:, PRIORITY].sum(1) / e0[PRIORITY].sum())
    og = 10 * np.log10(e[:, ~PRIORITY].sum(1) / e0[~PRIORITY].sum())
    return pg, og


def _band_coherence(S):
    """타격 스펙트럼으로 계산한 PEQ_BANDS 밴드별 coherence γ²."""
    sr = S["sr"]
    freqs = np.fft.rfftfreq(common.NFFT_H, 1 / sr)
    H = S["H"]
    Sxy, Sxx, Syy = H["G"].mean(0), H["P1"].mean(0), H["P2"].mean(0)
    gamma2 = []
    for fc in PEQ_BANDS:
        m = (freqs >= fc / 2 ** (1 / 6)) & (freqs < fc * 2 ** (1 / 6))
        gamma2.append(float(np.abs(Sxy[m].sum()) ** 2 / (Sxx[m].sum() * Syy[m].sum() + 1e-20)))
    return freqs, Sxy, gamma2


def _phase_fir(S):
    """coherence가 충분한 밴드의 교차 스펙트럼 위상을 없애는 FIR. → (h, 보정 밴드 목록)"""
    sr = S["sr"]
    freqs, Sxy, gamma2 = _band_coherence(S)
    on = (np.array(gamma2) >= GAMMA).astype(float)
    if on.max() <= 0:
        return None, None
    weight = np.interp(np.log2(np.maximum(freqs, 1)), np.log2(PEQ_BANDS), on, left=0, right=0)
    phi = np.unwrap(np.angle(_smooth(Sxy, freqs, FRAC))) * weight
    phi_fir = np.interp(np.fft.rfftfreq(NTAP, 1 / sr), freqs, phi)
    h = np.roll(np.fft.irfft(np.exp(-1j * phi_fir), NTAP), NTAP // 2) * np.hanning(NTAP)
    return h, [fc for fc, o in zip(PEQ_BANDS, on) if o]


def _fir_response(h, freqs, sr):
    """중앙 정렬된 FIR h의 주파수 응답 (freqs 위치에서)."""
    n = np.arange(NTAP) - NTAP // 2
    return np.exp(-1j * np.outer(2 * np.pi * freqs / sr, n)) @ h


def fit(segs):
    """segs → 보정 정보 dict. 'apply' 키가 False면 보정하지 않는다는 판정."""
    S = stats(segs)
    sr, f = S["sr"], S["f"]
    lag = int(round(SEARCH_MS * 1e-3 * sr))
    _, _, gamma2 = _band_coherence(S)
    base = dict(coh=gamma2, n_hits=int(len(S["H"]["G"])))

    h, band = _phase_fir(S)
    if h is None:
        return dict(base, apply=False, stage="위상 보정 대역", why=f"coherence ≥ {GAMMA}인 밴드 없음")

    G0 = _fir_response(h, f, sr)
    H1, H2 = _lowpass_power(F1, f, sr), _lowpass_power(F2, f, sr)
    lags = np.arange(-lag, lag + 1)

    def phasor(d):
        return np.exp(2j * np.pi * np.outer(np.atleast_1d(d), f) / sr)

    def best(D1, D2):
        """d1 ∈ D1, d2 ∈ D2 중 '밖 변화 ≥ −중요 이득'을 만족하며 중요 이득이 최대인 조합."""
        found = None
        A2 = (H2 - H1) * phasor(D2)
        for d1, a1 in zip(D1, H1 * phasor(D1)):
            pg, og = _score(S, G0[None] * (a1[None] + A2 + (1 - H2)))
            ok = og >= -pg
            if ok.any():
                j = int(np.argmax(np.where(ok, pg, -1e9)))
                if found is None or pg[j] > found[0]:
                    found = (float(pg[j]), int(d1), int(D2[j]))
        return found

    coarse = best(lags[::4], lags[::4])     # 4샘플 간격으로 먼저 찾고
    if coarse is None:
        j = judge(segs, dict(h=h, d1=0, d2=0, apply=True))
        return dict(base, apply=False, stage="지연 탐색", band=band, d1=0, d2=0,
                    why="어떤 지연에서도 중요 대역 밖 손실이 이득보다 큼",
                    cand_pg=j["pg"], cand_og=j["og"], cand_ew=j["ew"], cand_g=j["g"])

    fine = best(np.arange(max(-lag, coarse[1] - 4), min(lag, coarse[1] + 4) + 1),   # 주변 ±4샘플 정밀 탐색
                np.arange(max(-lag, coarse[2] - 4), min(lag, coarse[2] + 4) + 1))
    corr = dict(base, h=h, d1=fine[1], d2=fine[2], band=band)
    j = judge(segs, dict(corr, apply=True))
    ok = j["pg"] > MIN_GAIN and j["og"] >= -j["pg"]
    if ok:
        why = "통과"
    elif j["pg"] <= MIN_GAIN:
        why = f"중요 대역 이득 ≤ {MIN_GAIN} dB"
    else:
        why = "중요 대역 밖 손실이 이득보다 큼"
    return dict(corr, apply=ok, why=why, stage="통과" if ok else "최종 판정",
                fit_pg=j["pg"], fit_og=j["og"], fit_ew=j["ew"],
                cand_pg=j["pg"], cand_og=j["og"], cand_ew=j["ew"], cand_g=j["g"])


def apply(c, b, sr):
    """뒷면 신호 b에 보정 적용: FIR 위상 보정 → 100 Hz 아래 d1, 100–300 Hz d2 지연."""
    if not c or not c.get("apply"):
        return b.copy()
    y = fftconvolve(b, c["h"], mode="full")[NTAP // 2: NTAP // 2 + len(b)]
    low1 = sosfiltfilt(butter(4, F1, "low", fs=sr, output="sos"), y)
    low2 = sosfiltfilt(butter(4, F2, "low", fs=sr, output="sos"), y)
    return common.shift(low1, c["d1"]) + common.shift(low2 - low1, c["d2"]) + (y - low2)


def judge(segs, c):
    """실제로 보정한 신호의 합산 에너지로 pg / og / ew / g 계산."""
    e0 = ec = 0
    for f, b, sr in segs:
        freqs = np.fft.rfftfreq(common.NFFT_R, 1 / sr)
        masks = common.band_masks(freqs)
        F, B0, BC = common.stft(f), common.stft(b), common.stft(apply(c, b, sr))
        e0 = e0 + np.array([(np.abs(F + B0)[:, m] ** 2).sum() for m in masks])
        ec = ec + np.array([(np.abs(F + BC)[:, m] ** 2).sum() for m in masks])
    return dict(pg=float(10 * np.log10(ec[PRIORITY].sum() / e0[PRIORITY].sum())),
                og=float(10 * np.log10(ec[~PRIORITY].sum() / e0[~PRIORITY].sum())),
                ew=float(10 * np.log10(ec.sum() / e0.sum())),
                g=10 * np.log10(ec / e0), lvl=10 * np.log10(e0 / e0.max()))
