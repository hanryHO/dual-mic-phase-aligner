# core/io.py
# WAV 파일 읽기 / 쓰기
# ─────────────────────────────────────────────────────────────────────────────
# 입력 요구 사양 (모두 ValueError):
#   - 채널 수 : 반드시 2 (N_CHANNELS)
#   - 샘플레이트: SUPPORTED_SAMPLE_RATES 중 하나 (44100 / 48000 Hz)
#   - 비트 깊이 : SUPPORTED_SUBTYPES 중 하나 (PCM_16 / PCM_24)
#
# 내부 표현: float64, [-1.0, 1.0]  (soundfile이 dtype='float64'로 읽으며 정규화)
# 반환 sr 은 파일의 실제 샘플레이트이므로, 탐색 범위는 config.max_search_samples(sr) 사용
# 출력 비트 깊이: BIT_DEPTH_DEFAULT (24 bit)
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import soundfile as sf

import config


def load_wav(path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """2채널 WAV(44.1/48 kHz, 16/24 bit)를 읽어 float64 배열로 반환한다.

    Parameters
    ----------
    path : str
        입력 WAV 파일 경로.

    Returns
    -------
    ch1 : np.ndarray, shape (N,), float64, [-1.0, 1.0]
    ch2 : np.ndarray, shape (N,), float64, [-1.0, 1.0]
    sr  : int  — 파일의 실제 샘플레이트 (44100 또는 48000)

    Raises
    ------
    ValueError
        채널 수, 샘플레이트, 비트 깊이가 요구 사양과 다를 때.
    FileNotFoundError
        파일이 존재하지 않을 때.
    """
    info = sf.info(path)

    # ── 사양 검사 ─────────────────────────────────────────────────────────
    if info.channels != config.N_CHANNELS:
        raise ValueError(
            f"채널 수 오류: {info.channels}ch — {config.N_CHANNELS}ch 파일만 허용합니다."
        )
    if info.samplerate not in config.SUPPORTED_SAMPLE_RATES:
        raise ValueError(
            f"샘플레이트 오류: {info.samplerate} Hz — "
            f"{config.SUPPORTED_SAMPLE_RATES} Hz 파일만 허용합니다."
        )
    if info.subtype not in config.SUPPORTED_SUBTYPES:
        raise ValueError(
            f"비트 깊이 오류: {info.subtype} — "
            f"{config.SUPPORTED_SUBTYPES} 파일만 허용합니다."
        )

    # ── 읽기 및 정규화 ────────────────────────────────────────────────────
    # soundfile은 PCM_16 / PCM_24를 float64 [-1, 1]로 자동 정규화해서 반환한다.
    data, sr = sf.read(path, dtype="float64", always_2d=True)
    # data shape: (N, 2)

    ch1 = data[:, 0]
    ch2 = data[:, 1]

    return ch1, ch2, sr


def save_wav(
    path: str,
    ch1: np.ndarray,
    ch2: np.ndarray | None,
    sr: int,
    bit_depth: int = config.BIT_DEPTH_DEFAULT,
) -> None:
    """float64 배열을 WAV 파일로 저장한다.

    Parameters
    ----------
    path      : 출력 파일 경로.
    ch1       : (N,) float64, [-1.0, 1.0]
    ch2       : (N,) float64, [-1.0, 1.0] — None이면 ch1만 모노로 저장.
    sr        : 샘플레이트 (int).
    bit_depth : 출력 비트 깊이. 기본값 24 (config.BIT_DEPTH_DEFAULT).
                16 또는 24만 허용.

    Raises
    ------
    ValueError
        bit_depth가 16 또는 24가 아닐 때.
    """
    _BIT_DEPTH_MAP = {16: "PCM_16", 24: "PCM_24"}
    if bit_depth not in _BIT_DEPTH_MAP:
        raise ValueError(f"bit_depth={bit_depth} — 16 또는 24만 허용합니다.")

    subtype = _BIT_DEPTH_MAP[bit_depth]

    if ch2 is None:
        data = ch1  # shape (N,) → mono
    else:
        data = np.stack([ch1, ch2], axis=1)  # shape (N, 2) → stereo

    sf.write(path, data, sr, subtype=subtype)
