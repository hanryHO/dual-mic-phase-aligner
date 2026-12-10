"""2마이크 녹음 자동 위상 정렬 (인과 올패스 방식).

사용법
    # 2채널 WAV (L = 앞면, R = 뒷면)
    python run_align.py take1.wav take2.wav --out results

    # 앞면·뒷면이 따로 녹음된 모노 WAV 쌍
    python run_align.py --pair front.wav rear.wav --out results

    옵션  --no-cv  : 반분 교차 확인 생략 (계산 시간 약 1/3)
          --no-mid : 중역 보호 조건 끔 (청음 비교용)

같은 마이크 배치에서 녹음한 테이크를 여러 개 넣으면 함께 써서 하나의 보정을 구한다.

출력 (입력 파일마다)
    <이름>_aligned.wav     : L = 보정된 앞면, R = 보정된 뒷면
    <이름>_sum_before.wav  : 보정 전 1:1 합산
    <이름>_sum_after.wav   : 보정 후 1:1 합산 (before와 같은 게인으로 정규화 → 바로 비교 가능)
    report.txt             : 판정 근거
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

from core.allpass_aligner import fit, apply_pair, judge, report_lines

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_inputs(stereo_paths, pairs):
    """입력 파일 → ([(앞면, 뒷면, sr), ...], [이름, ...])"""
    segs, names = [], []
    for path in stereo_paths:
        x, sr = sf.read(path)
        segs.append((x[:, 0], x[:, 1], sr))
        names.append(os.path.splitext(os.path.basename(path))[0])
    for front_path, rear_path in pairs:
        front, sr = sf.read(front_path)
        rear, _ = sf.read(rear_path)
        n = min(len(front), len(rear))
        segs.append((front[:n], rear[:n], sr))
        names.append(os.path.splitext(os.path.basename(front_path))[0])
    return segs, names


def main():
    ap = argparse.ArgumentParser(description="2마이크 녹음 자동 위상 정렬")
    ap.add_argument("inputs", nargs="*", help="2채널 WAV (L = 앞면, R = 뒷면)")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("FRONT", "REAR"),
                    help="앞면·뒷면 모노 WAV 쌍 (여러 번 지정 가능)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-cv", action="store_true", help="반분 교차 확인 생략")
    ap.add_argument("--no-mid", action="store_true", help="중역 보호 조건 끔 (청음 비교용)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    segs, names = load_inputs(args.inputs, args.pair)
    if not segs:
        ap.error("입력 파일이 없습니다")
    if len({sr for _, _, sr in segs}) > 1:
        ap.error("입력 파일들의 샘플레이트가 서로 다릅니다")

    print("보정 계산 중 (약 1분)...", flush=True)
    c = fit(segs, cv=not args.no_cv, mid=not args.no_mid)
    lines = ["입력: " + ", ".join(names)] + report_lines(c, segs[0][2])
    if c.get("apply") and len(segs) > 1:
        lines.append("파일별 결과 (중요 / 밖 / 전체, dB):")

    for name, (f, b, sr) in zip(names, segs):
        f_out, b_out = apply_pair(c, f, b)
        sf.write(os.path.join(args.out, f"{name}_aligned.wav"), np.c_[f_out, b_out], sr, subtype="PCM_24")

        gain = 0.89 / max(np.abs(f + b).max(), np.abs(f_out + b_out).max())   # 두 합산에 같은 게인
        sf.write(os.path.join(args.out, f"{name}_sum_before.wav"), (f + b) * gain, sr, subtype="PCM_24")
        sf.write(os.path.join(args.out, f"{name}_sum_after.wav"), (f_out + b_out) * gain, sr, subtype="PCM_24")

        if c.get("apply") and len(segs) > 1:
            j = judge([(f, b, sr)], c)
            lines.append(f"  {name}: {j['pg']:+.2f} / {j['og']:+.2f} / {j['ew']:+.2f}")

    print("\n".join(lines))
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
