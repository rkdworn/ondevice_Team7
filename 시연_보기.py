# -*- coding: utf-8 -*-
"""
시연_보기.py - 보드에서 live_demo.py(실시간 도난 감지)를 띄우고 그 화면을 노트북 창으로 본다.

  노트북 PowerShell에서 (프로젝트 폴더):
    python 코드\\시연_보기.py                                  # 카메라, mode P
    python 코드\\시연_보기.py --file clips/c002_T2_on.mp4      # 녹화 클립을 실제 속도로 재생하며 판정
    python 코드\\시연_보기.py --mode B1                        # VLM 없이 (llama-server 필요 없음)

  준비 (호스트 터미널, 한 번):
    - 카메라로 할 때: cd ~/theft/tools && WB=... EXP=... GAIN=0 ./cam_setup.sh  (이 창을 켜기 전에)
    - mode P · B3: llama-server를 먼저 띄운다 (CLAUDE.md의 VLM 명령)
  시작 후 처음 3초는 배경을 배운다. 그동안 화면에 아무도 없게 한다.
  키: q 또는 Esc = 끄기 (보드 쪽 ~/theft/live_runs/<이름>/ 에 live.mp4 · result.json이 남는다)
  판정 로그(placed, owner_away, taken, [판정] ...)는 이 PowerShell 창에 찍힌다.
  주의: 카메라는 한 프로그램만 쓸 수 있다. 카메라_미리보기.py · rec.sh와 같이 켜지 않는다.
"""
import argparse, subprocess, time

import cv2
import numpy as np


def frames(proc):
    """표준출력으로 오는 JPEG를 하나씩 꺼낸다."""
    buf = b''
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            return
        buf += chunk
        while True:
            s = buf.find(b'\xff\xd8')
            e = buf.find(b'\xff\xd9', s + 2) if s >= 0 else -1
            if s < 0 or e < 0:
                break
            yield buf[s:e + 2]
            buf = buf[e + 2:]
        if len(buf) > 8_000_000:
            buf = b''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['B1', 'P', 'B3'], default='P')
    ap.add_argument('--file', help='보드의 ~/theft 기준 클립 경로 (예: clips/c002_T2_on.mp4). 없으면 카메라')
    ap.add_argument('--name', help='결과 폴더 이름 (기본: 시각)')
    ap.add_argument('--sec', type=float, default=0, help='이 시간이 지나면 끝냄')
    ap.add_argument('--scale', type=float, default=1.0, help='창 크기 배율 (보내는 화면은 960x540)')
    a = ap.parse_args()
    name = a.name or time.strftime('%m%d_%H%M%S') + ('_' + a.file.split('/')[-1].split('_')[0] if a.file else '_cam')
    args = f'--mode {a.mode} --out live_runs/{name}'
    if a.file: args += f' --file {a.file}'
    if a.sec: args += f' --sec {a.sec}'
    remote = f"bash -c 'source ~/theft_py/env.sh && cd ~/theft && exec python3 live_demo.py {args}'"
    print('보드에 연결 중... 모델을 올리는 데 10~20초 걸린다.')
    proc = subprocess.Popen(['ssh', 'odai', remote], stdout=subprocess.PIPE)
    title = f'theft demo [{a.mode}] ' + (a.file or 'camera')
    try:
        for jpg in frames(proc):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if a.scale != 1.0:
                img = cv2.resize(img, None, fx=a.scale, fy=a.scale)
            cv2.imshow(title, img)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                break
        else:
            print('[끝] 영상이 끝났다. 아무 키나 누르면 창이 닫힌다.')
            cv2.waitKey(0)
    finally:
        proc.stdout.close()                     # 보드 쪽은 화면을 못 보내게 되면 결과를 저장하고 끝난다
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
        cv2.destroyAllWindows()
    print(f'[결과] 보드 ~/theft/live_runs/{name}/  (live.mp4, result.json)')


if __name__ == '__main__':
    main()
