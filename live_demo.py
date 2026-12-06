#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_demo.py - 실시간 도난 감지 시연 (호스트에서 실행). theft_detect.py의 함수 · 기준값을 그대로 쓴다.

  카메라:      python3 live_demo.py --mode P --out live_runs/run1
  녹화 클립:   python3 live_demo.py --mode P --file clips/c002_T2_on.mp4 --out live_runs/c002
  (보통은 노트북의 '코드/시연_보기.py'가 ssh로 이 프로그램을 띄우고 화면을 받아 보여 준다)

  화면: 위 = 시각 · FSM 상태 · 처리 fps · YOLO 호출 수, 아래 = 판정(THEFT/OWNER/UNKNOWN)과 경로
        경로 FAST = 경량 판정(옷 색)으로 바로 결론, VLM = 상위 판정(SmolVLM2), HOLD = 보류(UNKNOWN)
  출력: 표시된 화면을 JPEG로 표준출력에 계속 내보내고(노트북 뷰어용), --out 폴더에
        live.mp4(표시 화면 녹화본) · result.json(이벤트 · 판정)을 남긴다.
  주의: 시작 후 처음 3초는 배경을 배우는 시간이다. 화면에 아무도 없게 한다.
        카메라 설정(cam_setup.sh)은 이 프로그램을 켜기 전에 맞춘다(영상이 나오는 중에 바꾸면 노출이 틀어짐).
        VLM(P · B3)은 llama-server가 떠 있어야 한다. 없으면 상위 판정은 실패(vlm_fail) 처리된다.
  12-06 taker_pre(기본 2, --set taker_pre=0|1|2): 반출자 옷을 반출 확정 전에 스레드로 미리 묘사해 VLM 경로 판정을 앞당긴다 (theft_detect 참고).
"""
import argparse, json, os, subprocess, sys, threading, time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import theft_detect as td
import vlm_judge as vj


# ---------------------------------------------------------------- 입력: 카메라(ffmpeg MJPEG) 또는 녹화 클립
class CameraSource:
    """ffmpeg로 /dev/video0을 MJPEG 그대로 받아 최신 프레임만 보관한다 (밀린 프레임은 버림)."""
    def __init__(self, dev='/dev/video0'):
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        self.proc = subprocess.Popen([ff, '-hide_banner', '-loglevel', 'error', '-f', 'v4l2', '-input_format', 'mjpeg',
                                      '-video_size', '1280x720', '-framerate', '30', '-i', dev,
                                      '-c:v', 'copy', '-f', 'mjpeg', '-'], stdout=subprocess.PIPE)
        self.latest, self.count, self.alive = None, 0, True
        threading.Thread(target=self._reader, daemon=True).start()
        self.t0, self.seen = None, 0

    def _reader(self):
        buf = b''
        while self.alive:
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                self.alive = False; break
            buf += chunk
            while True:
                s = buf.find(b'\xff\xd8'); e = buf.find(b'\xff\xd9', s + 2) if s >= 0 else -1
                if s < 0 or e < 0: break
                self.latest = buf[s:e + 2]; self.count += 1; buf = buf[e + 2:]
            if len(buf) > 8_000_000: buf = b''

    def read(self):
        """(frame, t) 또는 (None, None: 끝). 새 프레임이 올 때까지 기다린다. 깨진 JPEG는 건너뛴다."""
        while True:
            while self.alive and self.count == self.seen:
                time.sleep(0.002)
            if not self.alive:
                return None, None
            self.seen = self.count
            f = cv2.imdecode(np.frombuffer(self.latest, np.uint8), cv2.IMREAD_COLOR)
            if f is not None:
                break
        now = time.perf_counter()
        if self.t0 is None: self.t0 = now
        return f, now - self.t0

    def close(self):
        self.alive = False
        try: self.proc.terminate()
        except Exception: pass


class FileSource:
    """녹화 클립을 실제 시간 속도로 재생한다 (처리가 느리면 밀린 프레임은 건너뜀 = 라이브와 같은 조건)."""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path)); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)); self.t0 = None; self.idx = -1

    def read(self):
        now = time.perf_counter()
        if self.t0 is None: self.t0 = now
        want = int((now - self.t0) * self.fps)
        if self.n > 0 and want >= self.n: return None, None
        if want <= self.idx:                              # 처리가 영상보다 빠르면 다음 프레임 시각까지 기다린다
            time.sleep(max(0.0, self.t0 + (self.idx + 1) / self.fps - time.perf_counter()))
            want = self.idx + 1
        while self.idx < want:
            ok = self.cap.grab(); self.idx += 1
            if not ok: return None, None
        ok, f = self.cap.retrieve()
        return (f, self.idx / self.fps) if ok else (None, None)

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- 판정: theft_detect.process()의 프레임 단위 버전
class LiveDetector:
    def __init__(self, p, tracker, mode, vlm_url, W, H, bg_sec=3.0):
        self.p, self.tr, self.mode, self.url = p, tracker, mode, vlm_url
        self.W, self.H = W, H
        self.sw = p['small_w']; self.sh = int(round(H * self.sw / W)); self.sc = W / self.sw
        self.area_small = self.sw * self.sh; self.near_px = p['near'] * W
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.bg_sec, self.bg_frames, self.bg = bg_sec, [], None
        self.state = 'BACKGROUND'; self.events = []
        self.persons, self.last_persons_t = [], -1.0
        self.hist = deque(); self.cand_box = self.cand_since = None
        self.roi_small = self.roi_full = None; self.obj_ref = self.bg_roi = self.info = None
        self.owner = None; self.near_last_t = None; self.last_present_t = None; self.absent_since = None; self.clear_prev_t = None
        self.t_away = None                                # 주인이 떠난 시각 (place_cancel용, theft_detect와 같음)
        self.gen = 0                                      # 놓임 세대 번호. 놓임 취소마다 1 증가 (주인 미리 묘사 스레드가 옛 결과를 쓰지 않게)
        self.roi_status, self.frac_obj, self.frac_bg = '', -1.0, -1.0
        self.t_take = self.t_absent = self.t_confirm = None; self.taker = None; self.back_since = None
        self.n_box = self.n_top_cut = self.n_tb_cut = 0; self.n = 0
        self.owner_attr = None; self.verdict = None; self.path = ''; self.detail = ''; self.vlm_busy = False
        self.change_out = 0.0; self.gate = False
        self.pre_th = None; self.lock = threading.Lock(); self.light = None; self.d = None; self.dark = False
        self.now = 0.0; self.t_verdict = None             # 판정이 화면에 뜬 영상 시각 (E2E = t_verdict - 실제 반출 시각)
        self.prev_t = None                                # 직전에 처리한 프레임 시각 (t_take 계산용)
        # 반출자 미리 묘사 (taker_pre, theft_detect와 같은 규칙). VLM 서버는 슬롯 1개(-np 1)라 묘사 · 판정을 vlm_lock으로 하나씩 보낸다
        #   (겹쳐 보내면 뒤 요청이 서버에서 기다리다 timeout 4초를 넘길 수 있다)
        self.vlm_lock = threading.Lock()
        self.tpre = {}                                    # (크롭 지문, 얼굴 가림) -> (속성, timings, 입력 그림)
        self.tpre_th = self.tpre_key = None; self.tpre_seq = 0   # 마지막으로 부탁한 미리 묘사 스레드 · 입력 · 번호
        self.tpre_calls, self.tpre_used, self.tpre_log = 0, None, []
        self.t_clear = None; self.vlm_asked = False       # 반출자 샘플 기준 시각, 상위 판정을 물었는지 (결과 기록용)

    def _small(self, f):
        g = cv2.cvtColor(cv2.resize(f, (self.sw, self.sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _mask_face(self):
        head_visible = self.n_box > 0 and self.n_top_cut < 0.5 * self.n_box
        return self.p['vlm_mask'] == 2 or (self.p['vlm_mask'] == 1 and head_visible)

    def _event(self, name, t):
        self.events.append(dict(event=name, t=round(t, 2)))
        print(f'[{t:6.2f}s] {name}', file=sys.stderr, flush=True)

    # ---- 상위 판정은 화면이 멈추지 않게 따로 돈다
    def _describe_owner(self, crop, gen):
        with self.vlm_lock:
            a, _, _, _, _ = vj.describe(crop, url=self.url, timeout=self.p['vlm_timeout'], mask=self._mask_face(),
                                        size=(self.p['vlm_w'], self.p['vlm_h']), short=bool(self.p['vlm_short']),
                                        prompt_v=self.p['vlm_prompt'], enh=bool(self.p['vlm_enhance']))
        with self.lock:
            if gen == self.gen:                           # 그사이 놓임이 취소됐으면 옛 주인 속성을 쓰지 않는다
                self.owner_attr = a

    def _describe_taker(self, crop, key, seq, gen):
        """반출자 미리 묘사 (taker_pre). 서버 차례가 왔을 때 더 새 부탁이 있거나 놓임이 취소됐으면 묻지 않는다."""
        with self.vlm_lock:
            if seq != self.tpre_seq or gen != self.gen:
                return
            t0 = self.now
            a, _, tries, tm, img = vj.describe(crop, url=self.url, timeout=self.p['vlm_timeout'], mask=key[1],
                                               size=(self.p['vlm_w'], self.p['vlm_h']), short=bool(self.p['vlm_short']),
                                               prompt_v=self.p['vlm_prompt'], enh=bool(self.p['vlm_enhance']))
        with self.lock:
            self.tpre_calls += tries
            self.tpre_log.append(dict(key=key[0], t_start=round(t0, 2), t_end=round(self.now, 2), ok=a is not None))
            if a is not None and gen == self.gen:         # 실패한 답은 두지 않는다 (확정 때 다시 물음)
                self.tpre[key] = (a, tm, img)

    def _taker_pre(self, t):
        """반출이 지금 확정된다면 쓸 반출자 VLM 입력(theft_detect와 같은 함수 · 같은 설정)을 미리 부탁한다 (taker_pre)."""
        p = self.p
        t_seen = self.prev_t if self.prev_t is not None else self.last_present_t + 1.0 / 30
        t_clear = self.clear_prev_t if self.clear_prev_t is not None else t_seen
        crops, _ = td.taker_crops(self.hist, self.roi_full, t_clear, t_seen, self.near_px)
        crops = crops[-p['max_samples']:]
        torso = bool(p['torso_low'] and self.n_box and self.n_tb_cut >= 0.5 * self.n_box)
        if not crops or not self.owner or not td.pre_needs_vlm(self.owner['crops'], crops, p, self.mode, torso):
            return
        tc = td.representative(crops)
        key = (td.crop_key(tc), self._mask_face())
        with self.lock:
            if key in self.tpre or key == self.tpre_key:
                return                                    # 같은 입력은 다시 묻지 않는다
            self.tpre_seq += 1; self.tpre_key = key       # 차례를 기다리던 옛 부탁은 묻지 않게 된다
            seq, gen = self.tpre_seq, self.gen
        self.tpre_th = threading.Thread(target=self._describe_taker, args=(tc, key, seq, gen), daemon=True)
        self.tpre_th.start()

    def _judge(self, oc, tc, light, token):
        if self.pre_th is not None:                       # 주인 묘사(vlm_pre)가 끝난 뒤에 묻는다 (서버 슬롯 1개)
            self.pre_th.join()
        mask = self._mask_face()
        pre = None
        if self.p['taker_pre']:
            key = (td.crop_key(tc), mask)
            if self.tpre_th is not None and key == self.tpre_key:
                self.tpre_th.join()                       # 같은 입력을 미리 묻는 중이면 새로 묻지 않고 그 답을 기다린다
            with self.lock:
                pre = self.tpre.get(key)                  # 크롭 화소 · 얼굴 가림이 같을 때만 재사용 (판정 불변)
                if pre is None:
                    self.tpre_seq += 1                    # 차례를 기다리는 다른 미리 묘사는 묻지 않게 (판정이 먼저)
        try:
            with self.vlm_lock:
                v = vj.judge(oc, tc, url=self.url, timeout=self.p['vlm_timeout'], mask=mask,
                             owner_attr=self.owner_attr, size=(self.p['vlm_w'], self.p['vlm_h']), short=bool(self.p['vlm_short']),
                             prompt_v=self.p['vlm_prompt'], enh=bool(self.p['vlm_enhance']), bag_core=bool(self.p['vlm_bag_core']),
                             taker_pre=pre)
        except Exception as e:
            v = dict(match=None, cue=None, sec=0, error=repr(e))
        with self.lock:
            if token != self.t_confirm:                   # 그사이 반출이 취소됐으면 버린다 (N2)
                return
            self.tpre_used = bool(v.get('taker_reused'))
            if v['match'] is not None:
                self.verdict = {'different': 'THEFT', 'same': 'OWNER', 'unsure': 'UNKNOWN'}[v['match']]
                self.path = 'VLM' if self.verdict != 'UNKNOWN' else 'HOLD'
                self.detail = f"VLM {v['match']} ({v['cue']}) {v['sec']}s"
                if v['match'] == 'same' and self.dark:      # 너무 어두우면 같은 사람이라고 확정하지 않는다 (theft_detect와 같음)
                    self.verdict, self.path = 'UNKNOWN', 'HOLD'
                    self.detail += ' -> too dark to confirm owner'
                elif v['match'] == 'same' and self.p['same_max_d'] > 0 and (self.d or 0) >= self.p['same_max_d']:
                    self.verdict, self.path = 'UNKNOWN', 'HOLD'      # 색 차이가 큰데 same -> 확정하지 않음 (theft_detect와 같음)
                    self.detail += f' -> color d={self.d} too large to confirm owner'
                elif v['match'] == 'same' and not self.p['vlm_same']:
                    self.verdict, self.path = 'UNKNOWN', 'HOLD'      # same은 OWNER로 확정하지 않음 (theft_detect와 같음)
                    self.detail += ' -> same is not enough to confirm owner'
            else:
                self.verdict = 'THEFT' if light == 'THEFT' else 'UNKNOWN'
                self.path = 'FAST' if self.verdict == 'THEFT' else 'HOLD'
                self.detail = f"VLM fail ({v['error']}) -> light {light}"
            self.t_verdict = self.now
            self.vlm_busy = False
        print(f'[판정] {self.verdict} {self.path} {self.detail}', file=sys.stderr, flush=True)

    def _decide(self, t):
        p = self.p
        fo = td.color_feature(self.owner['crops']) if self.owner else None
        ft = td.color_feature(self.taker['crops']) if self.taker else None
        if fo is None or ft is None:
            self.verdict, self.path, self.detail = 'UNKNOWN', 'HOLD', 'not enough clothing samples'
            self.t_verdict = t
            return
        d_up, d_lo = float(np.linalg.norm(fo[0] - ft[0])), float(np.linalg.norm(fo[1] - ft[1]))
        torso = bool(p['torso_low'] and self.n_box and self.n_tb_cut >= 0.5 * self.n_box)
        d = d_up if torso else max(d_up, d_lo)            # theft_detect와 같음: 상체만 보이는 구도는 하의 구간을 안 씀
        light = 'THEFT' if d >= p['t_high'] else ('OWNER' if d < p['t_low'] else 'UNKNOWN')
        self.light, self.d = light, round(d, 1)
        self.dark = p['dark_L'] > 0 and fo[0][0] < p['dark_L'] and ft[0][0] < p['dark_L']
        call = self.mode == 'B3' or (self.mode == 'P' and light == 'UNKNOWN')
        if not call:
            self.verdict = light; self.path = 'FAST' if light != 'UNKNOWN' else 'HOLD'
            self.detail = f'color d={d:.1f}'
            self.t_verdict = t
            return
        self.verdict, self.path, self.detail, self.vlm_busy = None, 'VLM', f'color d={d:.1f} -> asking VLM...', True
        self.vlm_asked = True
        oc, tc = td.representative(self.owner['crops']), td.representative(self.taker['crops'])
        threading.Thread(target=self._judge, args=(oc, tc, light, self.t_confirm), daemon=True).start()

    def step(self, frame, t):
        p = self.p
        self.now = t
        g = self._small(frame)
        if self.bg is None:                               # 배경 배우기
            self.bg_frames.append(g)
            if t >= self.bg_sec and len(self.bg_frames) >= 10:
                self.bg = np.median(np.stack(self.bg_frames), axis=0).astype(np.uint8)
                self.state = 'EMPTY'; self._event('background_ready', t)
            return
        self.n += 1
        mask = (cv2.absdiff(g, self.bg) > p['diff_thr']).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        outside = mask.copy()
        if self.roi_small is not None:
            x1, y1, x2, y2 = self.roi_small; outside[y1:y2, x1:x2] = 0
        self.change_out = float(outside.mean()); gate = self.change_out > p['gate_min']; self.gate = gate
        # 사람 박스 유지 시간: 오프라인(process)의 stride*2/fps와 맞춘다. 처리가 느려 프레임 간격이 벌어지면 그만큼 늘린다.
        # (12-05: 0.5초로 두었더니 c014의 t_take가 오프라인 23.6초와 달리 21.23초로 나옴 - Fable 검토)
        dt = t - self._last_t if getattr(self, '_last_t', None) is not None else 1.0 / 30
        self._last_t = t
        self._dt = 0.9 * getattr(self, '_dt', 1.0 / 30) + 0.1 * max(1.0 / 30, dt)
        hold = p['stride'] * 2 * self._dt
        if gate and (self.n - 1) % p['stride'] == 0:
            self.persons = self.tr(frame, t); self.last_persons_t = t
        elif not gate or t - self.last_persons_t > hold:
            self.persons = []
        sc = self.sc
        pmask = np.zeros_like(mask)
        for q in self.persons:
            x1, y1, x2, y2 = q['box']; mx, my = (x2 - x1) * 0.10, (y2 - y1) * 0.05
            cv2.rectangle(pmask, (int((x1 - mx) / sc), int((y1 - my) / sc)), (int((x2 + mx) / sc), int((y2 + my) / sc)), 1, -1)
        if self.persons and (self.n - 1) % p['stride'] == 0:
            ref = self.roi_full if self.roi_full is not None else ([v * sc for v in self.cand_box] if self.cand_box is not None else None)
            near_list = []
            for q in self.persons:
                d = td.box_dist(q['box'], ref) if ref is not None else 0.0
                if ref is None or d < self.near_px * 1.5:
                    x1, y1, x2, y2 = [int(round(v)) for v in q['box']]
                    cut = x1 <= p['edge_px'] or x2 >= self.W - p['edge_px']
                    self.n_box += 1; self.n_top_cut += int(y1 <= p['edge_px'])
                    self.n_tb_cut += int(y1 <= p['edge_px'] and y2 >= self.H - p['edge_px'])   # 상체만 보임 (torso_low)
                    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(self.W, x2), min(self.H, y2)
                    crop = (frame[y1:y2, x1:x2].copy(), cut) if (x2 > x1 and y2 > y1) else None
                    near_list.append((q['id'], q['box'], d, crop))
            self.hist.append((t, near_list))
        while self.hist and t - self.hist[0][0] > 10.0:
            self.hist.popleft()

        if self.state == 'EMPTY':
            obj = (mask & (1 - pmask)).astype(np.uint8)
            num, _, stats, _ = cv2.connectedComponentsWithStats(obj, 8)
            best = None
            for i in range(1, num):
                x, y, w, h, a = stats[i]
                if a < p['min_obj_area'] * self.area_small or a > p['max_obj_area'] * self.area_small: continue
                if x <= 1 or y <= 1 or x + w >= self.sw - 1 or (y + h >= self.sh - 1 and not p['edge_bottom']): continue
                if best is None or a > best[4]: best = (x, y, x + w, y + h, a)
            if best is not None:
                b = best[:4]
                if self.cand_box is not None and td.iou(b, self.cand_box) > 0.5:
                    if t - self.cand_since >= p['place_sec']:
                        x1, y1, x2, y2 = self.cand_box
                        self.roi_small = (max(0, x1 - 1), max(0, y1 - 1), min(self.sw, x2 + 1), min(self.sh, y2 + 1))
                        self.roi_full = [v * sc for v in self.roi_small]
                        rx1, ry1, rx2, ry2 = self.roi_small
                        self.obj_ref = g[ry1:ry2, rx1:rx2].astype(np.int16); self.bg_roi = self.bg[ry1:ry2, rx1:rx2].astype(np.int16)
                        self.info = np.abs(self.obj_ref - self.bg_roi) > p['diff_thr']
                        self.state = 'PLACED'
                        crops, _ = td.nearest_crops(self.hist, self.roi_full, self.cand_since + 0.3, t + 1e-6, self.near_px)
                        if len(crops) < 3:
                            before, _ = td.nearest_crops(self.hist, self.roi_full, self.cand_since - 3.0, self.cand_since + 0.3, self.near_px)
                            crops = before + crops
                        self.owner = dict(crops=crops[-p['max_samples']:])
                        self.near_last_t = t; self.last_present_t = t; self._event('placed', t)
                else:
                    self.cand_box, self.cand_since = b, t
            else:
                self.cand_box = self.cand_since = None
            return

        # PLACED / OWNER_AWAY / TAKEN: 물건 자리 상태
        rx1, ry1, rx2, ry2 = self.roi_small
        cur = g[ry1:ry2, rx1:rx2].astype(np.int16)
        vis_px = self.info & (pmask[ry1:ry2, rx1:rx2] == 0); n_info = int(self.info.sum())
        see_now = False
        if n_info == 0 or vis_px.sum() < p['vis_min'] * n_info:
            status, self.frac_obj, self.frac_bg = 'occluded', -1.0, -1.0
            if p['see_through'] and n_info > 0 and self.absent_since is None:      # theft_detect.py와 같음 (빈 책상을 본 뒤에는 안 씀): 사람이 물건 뒤에 서면 박스만 덮고 물건은 그대로
                fo = float((np.abs(cur - self.obj_ref) <= p['diff_thr'])[self.info].mean())
                if fo >= p['see_frac'] and td.occluder_differs(g, mask, pmask, self.roi_small, self.obj_ref, self.info, p['diff_thr']):
                    status, self.frac_obj, see_now = 'present', fo, True
        else:
            self.frac_obj = float((np.abs(cur - self.obj_ref) <= p['diff_thr'])[vis_px].mean())
            self.frac_bg = float((np.abs(cur - self.bg_roi) <= p['diff_thr'])[vis_px].mean())
            status = 'present' if self.frac_obj >= p['present_frac'] else ('absent' if self.frac_bg >= p['absent_frac'] else 'unclear')
        self.roi_status = status
        near_now = [q for q in self.persons if td.box_dist(q['box'], self.roi_full) < self.near_px]

        if self.state == 'TAKEN':
            if p['return_sec'] > 0 and (status == 'present' or (status == 'unclear' and p['return_unclear'])) and not near_now:
                if self.back_since is None: self.back_since = t
                if t - self.back_since >= p['return_sec']:
                    self.state = 'OWNER_AWAY'; self._event('returned', t)
                    with self.lock:
                        self.t_take = self.t_absent = self.t_confirm = self.taker = None
                        self.absent_since = self.back_since = self.prev_t = self.clear_prev_t = None; self.last_present_t = t
                        self.verdict, self.path, self.detail, self.vlm_busy = None, '', 'object returned -> cancelled', False
                        self.light = self.d = self.t_verdict = None
                        self.tpre_used, self.vlm_asked, self.t_clear = None, False, None
            else:
                self.back_since = None
            return

        if near_now: self.near_last_t = t
        if self.state == 'PLACED' and self.owner and len(self.owner['crops']) < p['max_samples'] and self.hist and self.hist[-1][0] == t:
            c, _ = td.nearest_crops([self.hist[-1]], self.roi_full, t, t + 1e-6, self.near_px)
            self.owner['crops'] += c
        if self.state == 'PLACED' and t - self.near_last_t >= p['away_sec']:
            self.state = 'OWNER_AWAY'; self.t_away = t
            if p['roi_refine'] and status == 'present':
                x1, y1, x2, y2 = self.roi_small
                m = (mask & (1 - pmask)).astype(np.uint8)
                num, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
                nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                for i in range(1, num):
                    x, y, w, h, a = stats[i]
                    if x > x2 + 1 or x + w < x1 - 1 or y > y2 + 1 or y + h < y1 - 1: continue
                    if a > p['max_obj_area'] * self.area_small: continue
                    nx1, ny1, nx2, ny2 = min(nx1, x), min(ny1, y), max(nx2, x + w), max(ny2, y + h)
                new = (max(0, nx1 - 1), max(0, ny1 - 1), min(self.sw, nx2 + 1), min(self.sh, ny2 + 1))
                ratio = (new[2] - new[0]) * (new[3] - new[1]) / max(1, (x2 - x1) * (y2 - y1))
                too_wide = p['refine_max'] > 0 and ratio > p['refine_max']     # theft_detect와 같음
                if new != self.roi_small and (new[2] - new[0]) * (new[3] - new[1]) <= 2 * p['max_obj_area'] * self.area_small and not too_wide:
                    self.roi_small = new; self.roi_full = [v * sc for v in new]
                    rx1, ry1, rx2, ry2 = new
                    self.obj_ref = g[ry1:ry2, rx1:rx2].astype(np.int16); self.bg_roi = self.bg[ry1:ry2, rx1:rx2].astype(np.int16)
                    self.info = np.abs(self.obj_ref - self.bg_roi) > p['diff_thr']
            self._event('owner_away', t)
            if p['vlm_pre'] and self.mode != 'B1' and self.owner and self.owner['crops']:
                self.pre_th = threading.Thread(target=self._describe_owner, args=(td.representative(self.owner['crops']), self.gen), daemon=True)
                self.pre_th.start()
        # 반출자 미리 묘사 (taker_pre): 1 = 물건이 처음 가려지는 프레임, 2 = 빈 책상이 처음 보이는 프레임 (주인이 떠난 뒤만)
        clear_now = status == 'present' and not see_now
        pre_now = p['taker_pre'] and self.mode != 'B1' and self.state == 'OWNER_AWAY' and (
            (p['taker_pre'] == 1 and not clear_now and self.clear_prev_t is None) or
            (p['taker_pre'] == 2 and status == 'absent' and self.absent_since is None))
        if status == 'present':
            self.last_present_t, self.absent_since, self.prev_t = t, None, None
            if not see_now: self.clear_prev_t = None
        elif self.prev_t is None:
            self.prev_t = t                               # 마지막으로 보인 뒤 처음 처리한 프레임 = process()의 last_present + 1/fps
        if not (status == 'present' and not see_now) and self.clear_prev_t is None:
            self.clear_prev_t = t                         # 가리지 않고 보인 마지막 뒤 처음 프레임 (반출자 옷 샘플 기준)
        if pre_now:
            self._taker_pre(t)
        if status == 'absent':
            if self.absent_since is None: self.absent_since = t
            if t - self.absent_since >= p['debounce'] and p['place_cancel'] and (self.t_away is None or self.absent_since < self.t_away):
                # 주인이 떠나기 전에 없어지기 시작함 -> 놓임 취소, 처음부터 다시 찾는다 (theft_detect와 같음)
                self._event('place_cancelled', t)
                self.state = 'EMPTY'
                with self.lock:
                    self.gen += 1
                    self.tpre.clear(); self.tpre_key = None   # 미리 묘사한 반출자 답도 버린다
                self.cand_box = self.cand_since = None
                self.roi_small = self.roi_full = None; self.obj_ref = self.bg_roi = self.info = None
                self.owner = self.owner_attr = None
                self.near_last_t = self.last_present_t = self.absent_since = self.t_away = None
                self.prev_t = self.clear_prev_t = None
                self.roi_status, self.frac_obj, self.frac_bg = '', -1.0, -1.0
            elif t - self.absent_since >= p['debounce']:
                self.state = 'TAKEN'; self.t_absent = self.absent_since
                t_seen = self.prev_t if self.prev_t is not None else self.last_present_t + 1.0 / 30
                self.t_take = td.take_time(t_seen, self.t_absent, p)
                self.t_confirm = t
                t_clear = self.clear_prev_t if self.clear_prev_t is not None else t_seen
                self.t_clear = t_clear
                crops, tid = td.taker_crops(self.hist, self.roi_full, t_clear, t_seen, self.near_px)
                self.taker = dict(id=tid, crops=crops[-p['max_samples']:])
                self._event('taken', t)
                self._decide(t)

    # ---- 화면 표시
    def draw(self, frame, t, fps):
        vis = frame.copy()
        for q in self.persons:
            x1, y1, x2, y2 = map(int, q['box']); cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if self.roi_full is not None:
            x1, y1, x2, y2 = map(int, self.roi_full); cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        W, H = self.W, self.H
        cv2.rectangle(vis, (0, 0), (W, 44), (0, 0, 0), -1)
        roi = f'  roi={self.roi_status}' if self.state in ('PLACED', 'OWNER_AWAY', 'TAKEN') else ''
        top = f'{t:6.1f}s  [{self.mode}]  STATE: {self.state}{roi}   {fps:4.1f} fps   YOLO {self.tr.calls}  gate={"on" if self.gate else "off"}'
        if self.state == 'BACKGROUND':
            top = f'{t:6.1f}s  learning background... keep the scene EMPTY   {fps:4.1f} fps'
        cv2.putText(vis, top, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.rectangle(vis, (0, H - 70), (W, H), (0, 0, 0), -1)
        if self.verdict is None and self.path != 'VLM':
            text, color = 'VERDICT: waiting (no take yet)', (200, 200, 200)
        elif self.verdict is None:
            text, color = 'VERDICT: ... (VLM judging)', (0, 200, 255)
        else:
            color = {'THEFT': (0, 0, 255), 'OWNER': (0, 200, 0), 'UNKNOWN': (0, 165, 255)}[self.verdict]
            text = f'VERDICT: {self.verdict}   path={self.path}'
        cv2.putText(vis, text, (12, H - 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        sub = self.detail
        if self.t_take is not None:
            sub += f'   t_take={self.t_take:.2f}s (gone {self.t_absent:.2f}s, confirmed {self.t_confirm:.2f}s)'
        cv2.putText(vis, sub, (12, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['B1', 'P', 'B3'], default='P')
    ap.add_argument('--file', help='녹화 클립으로 시연 (없으면 카메라)')
    ap.add_argument('--out', default='live_runs/run')
    ap.add_argument('--sec', type=float, default=0, help='이 시간이 지나면 끝냄(0이면 계속)')
    ap.add_argument('--model', default=td.DEFAULT_MODEL)
    ap.add_argument('--vlm-url', default='http://127.0.0.1:8080')
    ap.add_argument('--stream-width', type=int, default=960, help='노트북으로 보내는 화면 가로 크기')
    ap.add_argument('--no-stream', action='store_true', help='표준출력으로 화면을 보내지 않음')
    ap.add_argument('--set', nargs='*', default=[], help='theft_detect 파라미터 바꾸기, 예: --set vlm_enhance=1')
    a = ap.parse_args()
    # 화면(JPEG)만 원래 표준출력으로 보내고, 나머지 print · 라이브러리 로그는 모두 stderr로 돌린다
    sys.stdout.flush()
    stream = None if a.no_stream else os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    p = dict(td.P)
    for kv in a.set:
        k, v = kv.split('=', 1)
        if k not in p:
            raise SystemExit(f'[오류] 모르는 파라미터: {k}')
        p[k] = type(p[k])(v)
    td.P['crop_shape'] = p['crop_shape']       # nearest_crops가 전역값을 본다 (theft_detect와 같음)
    if a.mode != 'B1' and not vj.server_ok(a.vlm_url):
        print('[경고] llama-server가 없습니다. 상위 판정은 실패 처리됩니다.', file=sys.stderr, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = td.PersonTracker(a.model, p['conf'])
    tr.detect(np.zeros((720, 1280, 3), np.uint8))          # 워밍업 (첫 호출 지연 제거)
    src = FileSource(a.file) if a.file else CameraSource()
    det = None; writer = None
    frames, t_fps, fps = 0, time.perf_counter(), 0.0
    fps_log, n_done = [], 0
    print(f'[시작] {"파일 " + a.file if a.file else "카메라"}  mode={a.mode}  out={out}', file=sys.stderr, flush=True)
    try:
        while True:
            frame, t = src.read()
            if frame is None: break
            if det is None:
                H, W = frame.shape[:2]; det = LiveDetector(p, tr, a.mode, a.vlm_url, W, H)
            det.step(frame, t)
            n_done += 1
            frames += 1; now = time.perf_counter()
            if now - t_fps >= 1.0:
                fps, frames, t_fps = frames / (now - t_fps), 0, now
                fps_log.append(round(fps, 1))
            vis = det.draw(frame, t, fps)
            if writer is None and det.state != 'BACKGROUND':
                writer = cv2.VideoWriter(str(out / 'live.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), max(5, round(fps)), (det.W, det.H))
            if writer is not None: writer.write(vis)
            if stream is not None:
                small = cv2.resize(vis, (a.stream_width, int(a.stream_width * det.H / det.W)))
                ok, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                stream.write(buf.tobytes()); stream.flush()
            if a.sec and t >= a.sec: break
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        src.close()
        if writer is not None: writer.release()
        if det is not None:
            # 진행 중인 VLM 판정을 기다림 (주인+반출자 묘사, taker_pre면 앞선 미리 묘사 한 번까지)
            for _ in range(int(((3 if p['taker_pre'] else 2) * p['vlm_timeout'] + 2) / 0.1)):
                if not det.vlm_busy: break
                time.sleep(0.1)
            note = ''
            if det.verdict is None:                           # 반출 확정 전에 끝남: 오프라인 end_rule은 적용하지 않는다
                note = {'BACKGROUND': 'ended while learning background', 'EMPTY': 'no placement (offline: UNKNOWN)',
                        'PLACED': 'no take (offline: OWNER)', 'OWNER_AWAY': 'no take (offline: OWNER, or taken_at_end if absent)'
                        }.get(det.state, 'ended before VLM answer')
            res = dict(mode=a.mode, source=a.file or 'camera', state=det.state, verdict=det.verdict, path=det.path,
                       detail=det.detail, light=det.light, d=det.d, t_take=det.t_take, t_absent=det.t_absent,
                       t_confirm=det.t_confirm, t_verdict=det.t_verdict, note=note, events=det.events, yolo_calls=tr.calls,
                       t_clear=det.t_clear, vlm_asked=det.vlm_asked, taker_pre=p['taker_pre'], taker_pre_calls=det.tpre_calls,
                       taker_pre_used=det.tpre_used, taker_pre_log=det.tpre_log,
                       fps_median=float(np.median(fps_log)) if fps_log else None, fps_min=min(fps_log) if fps_log else None,
                       frames_processed=n_done, frames_in_source=getattr(src, 'n', None))
            (out / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'[끝] {res["verdict"]} {res["path"]} t_take={res["t_take"]}  -> {out}/live.mp4, result.json', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
