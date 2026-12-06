#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
peek.py - 영상의 특정 구간을 시각이 적힌 격자 사진 한 장으로 뽑는다 (반출 시각 t_take 라벨링 · 결과 확인용)

  python3 peek.py clips/test_T1.mp4 32 38          # 32~38초를 0.25초 간격으로
  python3 peek.py clips/test_T1.mp4 32 38 0.5      # 0.5초 간격
  python3 peek.py clips/test_T1.mp4 0 40 1 --cols 8  # 전체를 1초 간격으로
결과: <영상이름>_peek_<시작>-<끝>.jpg (영상과 같은 폴더)
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('clip')
ap.add_argument('start', type=float)
ap.add_argument('end', type=float)
ap.add_argument('step', type=float, nargs='?', default=0.25)
ap.add_argument('--cols', type=int, default=6)
ap.add_argument('--width', type=int, default=400, help='칸 하나의 가로 크기')
a = ap.parse_args()

cap = cv2.VideoCapture(a.clip)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
tiles, t = [], a.start
while t <= a.end + 1e-6:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, f = cap.read()
    if not ok:
        break
    h = int(f.shape[0] * a.width / f.shape[1])
    f = cv2.resize(f, (a.width, h))
    cv2.rectangle(f, (0, 0), (110, 30), (0, 0, 0), -1)
    cv2.putText(f, f'{t:.2f}s', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(f)
    t += a.step
cap.release()
if not tiles:
    raise SystemExit('[오류] 프레임을 읽지 못했습니다. 시간 범위를 확인하세요.')
while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
out = Path(a.clip).with_name(f'{Path(a.clip).stem}_peek_{a.start:g}-{a.end:g}.jpg')
cv2.imwrite(str(out), grid)
print(f'[저장] {out}')