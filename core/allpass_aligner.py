"""최종 방식: 인과 올패스 필터 최적화로 앞·뒷면 마이크의 저역 위상을 맞춘다.

배경
    이전 방식(fir_phase_eq)의 비인과 FIR 위상 보정은 타격 앞에 저역 울림(pre-ringing)을
    만들었고 블라인드 청음에서 뚜렷하게 들렸다. 인과 필터는 원리상 출력이 입력보다
    먼저 나올 수 없으므로 pre-ringing이 생기지 않는다.

구조
    앞면 → Q(z) = 2차 올패스 K개 직렬 (+ 정수 지연, 늦추는 방향만)
    뒷면 → R(z) = 2차 올패스 K개 직렬
    |Q| = |R| = 1 이라 각 채널의 음색(크기 응답)은 그대로이고, 합산 크기는
    두 채널의 위상 차 ∠R − ∠Q − ωd 로만 정해진다. 이 위상 차를 직접 최적화한다.

절차
    ① 통계: STFT(16384) 교차 스펙트럼, 1/3옥타브 밴드 40–1000 Hz
    ② 초기값: 이전 방식(FIR) 보정 위상을 coherence 가중 최소제곱으로 근사한 것 절반 + 무작위 절반
    ③ 최적화(L-BFGS-B, 재시작 8회): 중요 대역(63–125 Hz) 이득을 최대화하되
         - 중요 대역 밖 손실이 이득보다 크면 벌점
         - 160–1000 Hz 어느 밴드든 1 dB 넘게 손실되면 벌점 (중역 보호)
    ④ 판정(실제 필터 적용): 중요 > 0.1 dB, 밖 ≥ −중요, 160 Hz 이상 모든 밴드 ≥ −1 dB
    ⑤ 반분 교차 확인: 앞 절반으로 맞춘 보정이 뒤 절반에서도, 뒤 절반으로 맞춘 보정이
       앞 절반에서도 ④를 통과해야 적용. 맞춘 데이터에만 과적합된 보정을 막기 위함.
       최종 필터는 전체 데이터로 맞춘 것을 쓴다.

극점 범위: 주파수 25–200 Hz, 대역폭 8–200 Hz (좁은 극점의 긴 울림과 중역 위상 변화를 막기 위함)
한계: 기준값(1 dB, 200 Hz, 벌점 가중치 3)은 실험 데이터를 보며 경험적으로 정했고,
      같은 데이터로 평가했으므로 독립 검증은 아니다.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import sosfilt, butter

from core import common
from core import fir_phase_eq as fir
from core.common import BANDS
from core.fir_phase_eq import PRIORITY, MIN_GAIN

VERSION = "v14"
K = 4               # 채널당 2차 올패스 섹션 수
RESTARTS = 8        # 최적화 재시작 횟수
SEED = 0            # 난수 고정 → 같은 입력이면 같은 결과
FLO, FHI = 25.0, 200.0      # 극점 주파수 범위 (Hz)
FHI_NOMID = 450.0           # 중역 보호를 끌 때(mid=False)의 극점 상한
BW_MIN, BW_MAX = 8.0, 200.0  # 극점 대역폭 범위 (Hz)
MID_LO = 160        # 중역 보호 시작 밴드 (Hz)
MID_LIM = 1.0       # 중역 밴드 허용 손실 (dB)
MID_W = 3.0         # 중역 손실 벌점 가중치
MID = np.array([fc >= MID_LO for fc in BANDS])


def _sigmoid(u):
    return 0.5 * (1 + np.tanh(u / 2))


def _section_phase(w, rho, theta):
    """극점 반지름 rho, 각도 ±theta인 2차 올패스의 위상 응답 (rad)."""
    def one(t):
        return -w - 2 * np.arctan2(rho * np.sin(w - t), 1 - rho * np.cos(w - t))
    return one(theta) + one(-theta)


def _unpack(x, sr, mid=True):
    """최적화 변수 x(길이 4K+1) → (뒷면 rho, theta, 앞면 rho, theta, 지연 샘플).

    극점 주파수·대역폭을 시그모이드로 허용 범위 안에 묶어서, 제약 없는 최적화로 풀 수 있게 한다.
    """
    fhi = FHI if mid else FHI_NOMID

    def sections(v):
        freq = FLO * (fhi / FLO) ** _sigmoid(v[0::2])
        bw = BW_MIN + (BW_MAX - BW_MIN) * _sigmoid(v[1::2])
        return np.exp(-np.pi * bw / sr), 2 * np.pi * freq / sr

    rho_r, theta_r = sections(x[:2 * K])
    rho_q, theta_q = sections(x[2 * K:4 * K])
    return rho_r, theta_r, rho_q, theta_q, x[4 * K]


def _relative_phase(x, w, sr, mid=True):
    """뒷면 기준 앞면과의 위상 차 ∠R − ∠Q + ωd."""
    rho_r, theta_r, rho_q, theta_q, d = _unpack(x, sr, mid)
    phase_r = sum(_section_phase(w, r, t) for r, t in zip(rho_r, theta_r))
    phase_q = sum(_section_phase(w, r, t) for r, t in zip(rho_q, theta_q))
    return phase_r - phase_q + w * d


def _objective(x, S, sr, mid=True, tau=0.1):
    """최소화할 값 = −(중요 대역 이득 − 벌점). 벌점은 softplus로 매끄럽게 만든 hinge."""
    G = np.exp(1j * _relative_phase(x, 2 * np.pi * S["f"] / sr, sr, mid))
    e = fir.band_energy(S, G[None])[0]
    e0 = S["e0"]
    pg = 10 * np.log10(e[PRIORITY].sum() / e0[PRIORITY].sum())
    og = 10 * np.log10(e[~PRIORITY].sum() / e0[~PRIORITY].sum())
    g = 10 * np.log10(e / e0)
    penalty = tau * np.logaddexp(0, (-og - pg) / tau)
    if mid:
        penalty_mid = MID_W * np.sum(tau * np.logaddexp(0, (-g[MID] - MID_LIM) / tau))
    else:
        penalty_mid = 0.0
    return -(pg - penalty - penalty_mid)


def _optimize(segs, mid=True):
    """재시작 여러 번 중 목적함수가 가장 작은 해를 고른다."""
    S = fir.stats(segs)
    sr = S["sr"]
    rng = np.random.default_rng(SEED)
    best = None
    target_phase = weights = None

    # 이전 방식(FIR)이 보정을 했다면, 그 위상 응답을 초기값을 만드는 목표로 쓴다
    c_fir = fir.fit(segs)
    if c_fir.get("apply"):
        impulse = np.zeros(1 << 18)
        impulse[1 << 17] = 1
        y = fir.apply(c_fir, impulse, sr)
        Gf = np.fft.rfft(np.roll(y, -(1 << 17)))
        target_phase = np.interp(S["f"], np.fft.rfftfreq(1 << 18, 1 / sr), np.unwrap(np.angle(Gf)))
        weights = np.abs(S["Sxy"])
        weights = weights / weights.max()

    w = 2 * np.pi * S["f"] / sr
    for k in range(RESTARTS):
        if target_phase is not None and k < RESTARTS // 2:
            x0 = rng.normal(0, 1.5, 4 * K + 1)
            x0[-1] = rng.uniform(-60, 60)

            def phase_fit_error(x):
                return np.sum(weights * np.abs(np.exp(1j * _relative_phase(x, w, sr, mid))
                                               - np.exp(1j * target_phase)) ** 2)
            x0 = minimize(phase_fit_error, x0, method="L-BFGS-B").x
        else:
            x0 = np.r_[rng.normal(0, 1.5, 4 * K), rng.uniform(-60, 60)]
        r = minimize(_objective, x0, args=(S, sr, mid), method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    return dict(x=best.x, sr=sr, mid=mid)


def sos_of(c):
    """보정 dict → (뒷면 SOS, 앞면 SOS, 정수 지연). SOS는 scipy.signal.sosfilt 형식."""
    rho_r, theta_r, rho_q, theta_q, d = _unpack(c["x"], c["sr"], c.get("mid", True))

    def allpass_sos(rhos, thetas):
        # 2차 올패스: 분자 = 분모 계수를 뒤집은 것 → |H| = 1
        return np.array([[r * r, -2 * r * np.cos(t), 1, 1, -2 * r * np.cos(t), r * r]
                         for r, t in zip(rhos, thetas)])
    return allpass_sos(rho_r, theta_r), allpass_sos(rho_q, theta_q), int(round(d))


def apply_pair(c, f, b):
    """→ (보정된 앞면, 보정된 뒷면). 보정하지 않는 판정이면 원본 그대로.

    정수 지연은 항상 늦추는 방향으로만 적용한다 (인과성 유지).
    """
    if not c or not c.get("apply", True) or "x" not in c:
        return f.copy(), b.copy()
    sos_r, sos_q, d = sos_of(c)
    f_out, b_out = sosfilt(sos_q, f), sosfilt(sos_r, b)
    if d > 0:
        f_out = np.r_[np.zeros(d), f_out[:-d]]
    elif d < 0:
        b_out = np.r_[np.zeros(-d), b_out[:d]]
    return f_out, b_out


def judge(segs, c):
    """실제 필터를 적용한 합산 신호로 pg / og / ew / g 와 160 Hz 이상 밴드 최저(midmin) 계산."""
    e0 = ec = 0
    for f, b, sr in segs:
        freqs = np.fft.rfftfreq(common.NFFT_R, 1 / sr)
        masks = common.band_masks(freqs)
        S0 = common.stft(f + b)
        f_out, b_out = apply_pair(dict(c, apply=True), f, b)
        S1 = common.stft(f_out + b_out)
        e0 = e0 + np.array([(np.abs(S0[:, m]) ** 2).sum() for m in masks])
        ec = ec + np.array([(np.abs(S1[:, m]) ** 2).sum() for m in masks])
    g = 10 * np.log10(ec / e0)
    return dict(pg=float(10 * np.log10(ec[PRIORITY].sum() / e0[PRIORITY].sum())),
                og=float(10 * np.log10(ec[~PRIORITY].sum() / e0[~PRIORITY].sum())),
                ew=float(10 * np.log10(ec.sum() / e0.sum())), g=g, midmin=float(g[MID].min()))


def _passes(j, mid=True):
    return j["pg"] > MIN_GAIN and j["og"] >= -j["pg"] and (not mid or j["midmin"] >= -MID_LIM)


def _reason(j, mid=True):
    if j["pg"] <= MIN_GAIN:
        return f"중요 대역 이득 ≤ {MIN_GAIN} dB"
    if j["og"] < -j["pg"]:
        return "중요 대역 밖 손실이 이득보다 큼"
    if mid and j["midmin"] < -MID_LIM:
        return f"{MID_LO} Hz 이상 밴드 손실 > {MID_LIM} dB"
    return "통과"


def time_metrics(segs, c):
    """시간 영역 확인: 앞이 조용한 타격에서 300 Hz 이하 성분이
    타격 앞(−60 ~ −12 ms)·뒤(+100 ~ +400 ms)에서 보정 전보다 얼마나 변했는지(dB) 중앙값.
    타격 앞이 늘었다면 pre-ringing이 생겼다는 뜻이다.
    """
    pre, post = [], []
    for f, b, sr in segs:
        lp = butter(4, 300, "low", fs=sr, output="sos")
        s0 = f + b
        f_out, b_out = apply_pair(c, f, b)
        l0, l1 = sosfilt(lp, s0), sosfilt(lp, f_out + b_out)
        onsets = common.detect_onsets(f, b, sr)
        for i, o in enumerate(onsets):
            a = o - int(.45 * sr)
            if a < 0 or o + int(.4 * sr) > len(f) or (i > 0 and onsets[i - 1] > a):
                continue
            # 타격 앞 구간이 타격보다 30 dB 이상 조용한 경우만 사용
            if 10 * np.log10((s0[a:o - int(.15 * sr)] ** 2).mean() / (s0[o:o + int(.1 * sr)] ** 2).mean()) > -30:
                continue

            def energy(sig, t0, t1):
                return (sig[o + int(t0 * sr):o + int(t1 * sr)] ** 2).sum()
            h0, h1 = energy(l0, 0, .1), energy(l1, 0, .1)
            pre.append(10 * np.log10(energy(l1, -.06, -.012) / h1) - 10 * np.log10(energy(l0, -.06, -.012) / h0))
            if i + 1 >= len(onsets) or onsets[i + 1] > o + int(.4 * sr):
                post.append(10 * np.log10(energy(l1, .1, .4) / h1) - 10 * np.log10(energy(l0, .1, .4) / h0))

    def median(v):
        return float(np.median(v)) if v else None
    return median(pre), median(post), len(pre)


def fit(segs, cv=True, mid=True):
    """segs: [(앞면, 뒷면, sr), ...] → 보정 dict.

    주요 키
        apply : 최종 적용 여부
        full  : 전체 데이터 판정 결과,  cv : 반분 교차 확인 결과 (cv=True일 때)
        why   : 적용하지 않는 이유 (또는 "통과")
    mid=False: 중역 보호를 끔 (극점 상한 450 Hz, 중역 벌점·판정 없음). 청음 비교용.
    """
    c = _optimize(segs, mid)
    j = judge(segs, c)
    c.update(full=j, full_pass=_passes(j, mid))
    c["apply_no_cv"] = c["full_pass"]

    if cv and c["full_pass"]:
        first, second = common.split_halves(segs)
        results = []
        for fit_on, test_on, label in ((first, second, "앞 절반 → 뒤 절반"), (second, first, "뒤 절반 → 앞 절반")):
            cx = _optimize(fit_on, mid)
            jy = judge(test_on, cx)
            results.append(dict(dir=label, pass_=_passes(jy, mid), why=_reason(jy, mid),
                                pg=jy["pg"], og=jy["og"], midmin=jy["midmin"]))
        c["cv"] = results
        c["apply"] = all(r["pass_"] for r in results)
        if c["apply"]:
            c["why"] = "통과"
        else:
            c["why"] = "반분 교차 확인 실패 (" + "; ".join(f"{r['dir']}: {r['why']}" for r in results if not r["pass_"]) + ")"
    else:
        c["apply"] = c["full_pass"]
        c["why"] = _reason(j, mid)

    if c["apply"]:
        c["pre"], c["post"], c["n_hits"] = time_metrics(segs, c)
    return c


def describe(c):
    """보정 내용을 한 줄로 설명 (극점 주파수·대역폭, 지연)."""
    if not c.get("apply"):
        return f"보정 안 함 ({c['why']})"
    rho_r, theta_r, rho_q, theta_q, d = _unpack(c["x"], c["sr"], c.get("mid", True))
    sr = c["sr"]

    def fmt(rhos, thetas):
        poles = sorted(zip(rhos, thetas), key=lambda p: p[1])
        return ", ".join(f"{t * sr / (2 * np.pi):.0f} Hz(폭 {-np.log(r) * sr / np.pi:.0f})" for r, t in poles)
    dd = int(round(d))
    if dd == 0:
        delay_text = "지연 없음"
    elif dd > 0:
        delay_text = f"앞면 {dd}샘플 늦춤"
    else:
        delay_text = f"뒷면 {-dd}샘플 늦춤"
    return f"인과 올패스 — 뒷면 R: {fmt(rho_r, theta_r)} / 앞면 Q: {fmt(rho_q, theta_q)} / {delay_text}"


def report_lines(c, sr=None):
    """report.txt에 쓸 판정 근거."""
    options = ("중역 보호" if c.get("mid", True) else "중역 조건 끔(--no-mid, 극점 상한 450 Hz)") \
        + (", 반분 교차 확인" if "cv" in c else "")
    L = [f"알고리즘: {VERSION} (앞·뒷면 인과 2차 올패스 각 {K}개 + 정수 지연, 점수 직접 최적화, {options})",
         "판정: " + describe(c)]
    j = c["full"]
    L.append("맞춘 데이터 기준, 1:1 합산 소리의 레벨 변화" + ("" if c.get("apply") else " (후보, 적용 안 함)"))
    L.append(f"  중요 대역(63–125 Hz) {j['pg']:+.2f} dB / 중요 대역 밖 {j['og']:+.2f} dB / "
             f"전체(40–1000 Hz) {j['ew']:+.2f} dB / {MID_LO} Hz 이상 밴드 최저 {j['midmin']:+.2f} dB")
    cond = (f"  판정 조건: 중요 > {MIN_GAIN} dB → {'만족' if j['pg'] > MIN_GAIN else '불만족'}, "
            f"밖 ≥ −중요 → {'만족' if j['og'] >= -j['pg'] else '불만족'}")
    if c.get("mid", True):
        cond += f", {MID_LO} Hz 이상 모든 밴드 ≥ −{MID_LIM} dB → {'만족' if j['midmin'] >= -MID_LIM else '불만족'}"
    else:
        cond += " (중역 조건 끔)"
    L.append(cond)
    L.append("  밴드별 변화 (dB, [ ] = 중요 대역):")
    L.append("  " + "  ".join((f"[{fc}:{g:+.1f}]" if p else f"{fc}:{g:+.1f}") for fc, g, p in zip(BANDS, j["g"], PRIORITY)))
    if "cv" in c:
        L.append("반분 교차 확인 (한쪽 절반으로 맞춘 보정을 다른 절반에 적용):")
        for r in c["cv"]:
            L.append(f"  {r['dir']}: {'통과' if r['pass_'] else '실패'} — "
                     f"중요 {r['pg']:+.2f} / 밖 {r['og']:+.2f} / 중역 최저 {r['midmin']:+.2f} dB")
    if c.get("apply"):
        def fmt(v):
            return "측정 못 함(앞이 조용한 타격 없음)" if v is None else f"{v:+.1f} dB"
        L.append(f"시간 영역 확인 (앞이 조용한 타격 {c['n_hits']}개, 300 Hz 이하, 보정 전 대비): "
                 f"타격 앞 −60 ~ −12 ms {fmt(c['pre'])} / 타격 뒤 +100 ~ +400 ms {fmt(c['post'])}")
    return L
