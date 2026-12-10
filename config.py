# config.py
# 1단계(GCC-PHAT 지연·극성 추정) 모듈이 쓰는 상수
# ─────────────────────────────────────────────────────────────────────────────
# 입력 사양: 2채널, 44.1 / 48 kHz, 16 / 24 bit (리샘플링 없이 원본 사용)
# 탐색 범위는 시간(ms)으로 정하고 샘플 수는 샘플레이트에서 계산한다.
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_SAMPLE_RATES: tuple[int, ...] = (44_100, 48_000)   # Hz
SUPPORTED_SUBTYPES: tuple[str, ...] = ("PCM_16", "PCM_24")
SAMPLE_RATE: int = 48_000          # Hz — 합성 신호 기본 샘플레이트
N_CHANNELS: int = 2                # 입력은 반드시 2채널
BIT_DEPTH_DEFAULT: int = 24        # 출력 WAV 비트 깊이

MAX_SEARCH_MS: float = 3.0
# ms — 기본 지연 탐색 범위. 3 ms ≈ 마이크 간 거리 차 1 m (343 m/s 기준)

MAX_SEARCH_MS_MEASURED: float = 8.0
# ms — 실측 녹음 분석용 탐색 범위.
#   마이크 거리 차를 최대 250 cm까지 대비: 250 cm / 343 m/s ≈ 7.29 ms → 8 ms
#   8 ms = 352 샘플 @ 44.1 kHz, 384 샘플 @ 48 kHz


def max_search_samples(sr: int, ms: float = MAX_SEARCH_MS) -> int:
    """±ms 에 해당하는 탐색 반경(샘플)을 반환한다. (내림)

    ms=3: 48 kHz → 144, 44.1 kHz → 132
    ms=8: 48 kHz → 384, 44.1 kHz → 352
    """
    return int(ms * sr // 1000)


MAX_SEARCH_SAMPLES: int = max_search_samples(SAMPLE_RATE)   # = 144 @ 48 kHz
# 실측 파일을 처리할 때는 config.max_search_samples(sr, config.MAX_SEARCH_MS_MEASURED) 값을
# gcc_phat(max_lag=...) / estimate(max_search_samples=...)에 넘길 것.
