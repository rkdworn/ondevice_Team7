#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
theft_detect.py - 오프라인 도난 감지 (기말 프로젝트) 1차 버전

  S0 변화 감지   : 시작 빈 화면(배경)과 현재 프레임 차이. 매 프레임, 작은 해상도로 싸게.
  S1 사람 추적   : YOLO(사람만) + 간단한 IoU 추적. S0에서 '물건 밖' 변화가 있을 때만, STRIDE 프레임마다.
  S2 상태기계    : EMPTY -> PLACED(주인 등록) -> OWNER_AWAY -> TAKEN(반출자 지정)
  S3 경량 판정   : 주인 vs 반출자 상의 · 하의 색(Lab 중앙값) 거리 -> THEFT / OWNER / 애매(ESCALATE)
                   (상위 판정은 다음 단계에서 붙인다. 지금은 애매하면 UNKNOWN)

물건 종류 · 위치는 코드에 넣지 않는다: '빈 화면에 없던 덩어리가 사람 밖에서 생겨 그 자리에 머무는 것'을 물건으로 본다.

12-01 규칙 수정 (파라미터를 0으로 두면 1차 버전과 같다):
  end_rule   : 놓임 미감지 -> UNKNOWN(no_place). 물건이 없어졌는데 debounce 전에 영상이 끝나면 반출로 봄(note=taken_at_end),
               그때 가려져 있으면 UNKNOWN(end_occluded).
  return_sec : TAKEN 뒤 물건 자리에 무언가 다시 보이면(근처에 사람 없음) 반출 취소 (N2, 이벤트 returned)
  roi_refine : 주인이 떠날 때 ROI를 맞닿은 변화 덩어리까지 넓혀 다시 잡음 (이벤트 roi_refined)
  results.csv 에 note 열 추가
12-01 상위 판정 연결 (vlm_judge.py, llama-server 필요):
  --mode B1 : 경량 판정만 / P : 경량 판정이 애매할 때만 VLM (기본) / B3 : 반출마다 VLM
  VLM 답 different -> THEFT, same -> OWNER, unsure -> UNKNOWN (path=vlm)
  VLM 실패(시간 초과 등) -> 경량 결과가 THEFT면 THEFT, 아니면 UNKNOWN (path=vlm_fail). 상위 판정까지 간 경우는 OWNER로 내지 않음
  results.csv 에 mode, t_confirm(반출 확정 시각), d, vlm_match, vlm_cue, vlm_sec, vlm_error 열 추가
12-05 규칙 추가 (모두 0으로 두면 12-04 최종과 같다):
  edge_bottom  : 화면 아래 끝에 닿은 덩어리도 물건 후보
  see_through  : 사람 박스가 덮어도 물건이 통째로 그대로 보이면(see_frac 이상) '있음' (사람이 물건 뒤에 선 경우)
  place_cancel : 주인이 떠나기 전에 없어지면 반출이 아니라 놓임 취소 (이벤트 · path place_cancelled)
  return_unclear=0 : 반출 취소(N2)는 놓일 때 모습이 다시 보일 때만 (unclear로는 취소하지 않음)
  same_max_d   : 옷 색 차이가 크면 VLM same이어도 OWNER로 확정하지 않음 (path=vlm_colordiff)
  vlm_same=0   : VLM same은 UNKNOWN (path=vlm_same). 1이면 12-04처럼 OWNER
  bg_person_free : 배경 구간에서 사람이 보이는 프레임은 빼고 배경을 만듦 (이벤트 background)
  refine_max   : roi_refine으로 ROI가 원래의 이 배를 넘게 넓어지면 넓히지 않음 (이벤트 roi_refine_skipped)
  crop_shape   : 가로가 더 길거나 너무 작은 사람 박스(몸 일부)는 옷 샘플 후순위
  torso_low    : (미채택, 기본 0) 상체만 보이는 구도면 하의 색 차이로 바로 THEFT를 내지 않음 (results.csv torso 열)
12-06 taker_pre : (기본 2) 반출자 옷을 빈 책상이 보일 때(2) · 물건이 가려질 때(1) 미리 묘사, 확정 때 같은 크롭이면 그 답을 씀 (판정 불변, results.csv taker_pre_calls · taker_pre_used)

사용:
  python3 theft_detect.py clips/test_T1.mp4
  python3 theft_detect.py clips/*.mp4 --out results
  python3 theft_detect.py clips/test_T1.mp4 --video          # 확인용 주석 영상도 저장
결과: results/<클립이름>/result.json · timeline.csv · event_*.jpg · owner_*.jpg · taker_*.jpg
      results/results.csv (여러 클립 요약)
"""
import argparse, csv, hashlib, json, math, time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

def _default_model():
    """코드 옆 models/ 의 TensorRT 엔진(12-01 호스트에서 FP16으로 빌드) -> 같은 폴더의 .pt -> 수업 Lab03 경로 순서."""
    here = Path(__file__).resolve().parent / 'models'
    for f in (here / 'yolo26n.engine', here / 'yolo26n.pt'):
        if f.exists():
            return str(f)
    return str(Path.home() / 'projects/Lab03/models/yolo26n.pt')


DEFAULT_MODEL = _default_model()

# ---------------------------------------------------------------- 파라미터 (모두 초 · 비율 단위, 환경 하드코딩 없음)
P = dict(
    small_w=320,          # S0 처리 해상도 (가로)
    bg_start=0.5,         # 배경으로 쓸 구간 시작(초)  - 클립 시작 빈 화면
    bg_end=3.0,           # 배경으로 쓸 구간 끝(초)
    diff_thr=25,          # 밝기 차이 임계값 (0~255)
    gate_min=0.004,       # S0 게이트: 물건 밖 변화 비율이 이보다 크면 S1(YOLO) 실행
    stride=3,             # S1을 몇 프레임마다 돌릴지
    conf=0.30,            # 사람 검출 신뢰도
    min_obj_area=0.0015,  # 물건 후보 최소 크기 (화면 대비 비율)
    max_obj_area=0.15,    # 물건 후보 최대 크기 (너무 크면 조명 변화 등)
    place_sec=1.5,        # 같은 자리에 이만큼 머물면 PLACED
    near=0.25,            # '가까이 있다' 기준: ROI와 사람 박스 사이 거리 / 화면 가로
    away_sec=2.0,         # ROI 근처에 사람이 이만큼 없으면 OWNER_AWAY
    vis_min=0.5,          # 물건 픽셀이 이 비율 이상 보여야(사람에 덜 가려져야) 있음/없음 판단
    present_frac=0.6,     # 보이는 물건 픽셀 중 '놓일 때 물건 모습'과 같은 비율이 이 이상이면 '있음'
    absent_frac=0.6,      # 보이는 물건 픽셀 중 '빈 배경'과 같은 비율이 이 이상이면 '없음'
    edge_bottom=1,        # 화면 '아래' 끝에 닿은 덩어리도 물건 후보로 본다 (0 = 원래대로 네 변 모두 제외).
                          #   책상이 화면 아래 끝에 붙은 구도에서는 큰 물건(가방 등)이 아래 끝에 닿아 놓임을 못 잡는다.
                          #   사람은 YOLO 박스로 이미 빠지고, 사람이 들어오는 좌 · 우 · 위 끝은 계속 제외한다.
    see_through=1,        # 사람 박스가 물건 자리를 덮어 '가려짐'일 때도, 물건 픽셀 전체가 놓일 때 모습 그대로면 '있음' (0 = 원래대로).
                          #   사람이 책상 '뒤'에 서 있으면 박스는 물건을 덮지만 물건은 그대로 보인다. 이 시간을 '있음'으로 세지 않으면
                          #   '마지막으로 보인 시각'이 사람이 도착한 때로 잡혀 반출 시각이 몇 초 이르게 나온다.
                          #   손이 물건을 덮기 시작하면 픽셀이 바뀌므로 그때부터는 원래 규칙(가려짐)대로 동작한다.
                          #   가드: 주변 사람 옷 밝기가 물건과 diff_thr 안쪽이면 쓰지 않는다(옷이 덮은 것과 구별 불가, occluder_differs).
                          #   반출자 옷 샘플 구간은 이 규칙과 무관하게 '가리지 않고 보인 마지막 시각' 기준(판정은 원래와 같음).
    see_frac=0.85,        # see_through로 '있음'이라 하려면 물건 픽셀 중 놓일 때 모습과 같은 비율이 이 이상 (보통 '있음'은 present_frac 0.6).
                          #   사람이 물건 뒤에 서면 물건이 통째로 보여 0.9 이상이 나온다. 0.6 근처는 비슷한 색 옷이나
                          #   손에 든 물건이 자리에 겹친 경우라(예: 검은 파우치를 집어 허리춤에 든 채 서 있음) 믿지 않는다.
    place_cancel=1,       # 주인이 떠나기(OWNER_AWAY) 전에 물건이 없어지기 시작하면 반출이 아니라 '놓임 취소'로 보고 처음(EMPTY)부터 다시 찾는다 (0 = 원래대로).
                          #   주인이 물건을 다시 든 경우거나, 사람 몸 · 들고 온 물건을 잠깐 '놓임'으로 잘못 잡은 경우다.
                          #   원래대로면 이것이 반출로 확정돼 정작 나중의 진짜 반출을 놓친다.
    bg_person_free=1,     # 1: 배경 구간(bg_start~bg_end) 프레임 중 YOLO가 사람을 찾은 프레임은 빼고 중앙값 (0 = 원래대로 전부 사용).
                          #   처음 몇 초에 사람이 지나가면 배경에 사람이 섞여 변화 감지가 흔들린다. 사람이 없으면 원래와 똑같다.
                          #   사람 없는 프레임이 bg_min_frames보다 적으면 원래대로 전부 쓴다.
    bg_min_frames=10,
    refine_max=4.0,       # roi_refine으로 넓힌 ROI가 원래 ROI 넓이의 이 배를 넘으면 넓히지 않는다 (0 = 제한 없음, 원래대로).
                          #   주인이 가렸던 물건 일부를 되찾는 것이 목적이라 몇 배까지면 충분하다. 노출이 서서히 바뀌면
                          #   물건 주변 배경 전체가 '변화'가 되어 ROI가 크게 넓어지고, 물건이 없어져도 '있음'으로 남는다.
    crop_shape=1,         # 1: 옷 샘플에서 가로가 세로보다 긴 박스, 같은 구간 박스 넓이 중앙값의 40% 미만인 박스는 후순위
                          #   (화면 끝에 걸린 팔 · 몸 일부). 0 = 원래대로(좌우 끝에 잘린 박스만 후순위).
    torso_low=0,          # 1: ROI 근처 사람 박스의 절반 이상이 화면 위 · 아래 끝에 모두 닿으면(상체만 보이는 구도)
                          #   하의 색 차이(d_low)로는 바로 THEFT를 내지 않는다(d_up만 사용, 애매하면 VLM).
                          #   이런 구도에서 '하의 구간(박스 58~90%)'은 허리 · 엉덩이라 멘 가방 · 손에 든 물건이 색을 좌우한다.
                          #   12-05 미채택(0): 우리 구도를 포함해 거의 모든 사람 박스가 화면 높이 전체(705~714/720px)라
                          #   박스만으로는 '전신'과 '상체만'을 구별할 수 없어 한 번도 켜지지 않았다. 제대로 하려면
                          #   자세(키포인트) 모델로 어깨 · 엉덩이 위치를 찾아 구간을 잡아야 한다(향후 과제).
    edge_px=4,            # 사람 박스가 화면 좌 · 우 끝에 이만큼 붙으면 잘린 몸으로 보고 옷 샘플 후순위 (머리가 위로 잘리는 구도는 허용)
    debounce=1.0,         # 이만큼 계속 '없음'이면 반출 확정 (Ablation 대상)
    t_low=0.0,            # 옷 색 거리 < t_low  -> OWNER (Ablation A: 0/4/8/12). 12-01 기본값 12 -> 0:
                          #   색이 비슷하다는 이유만으로 OWNER를 확정하지 않는다 (어두운 c002에서 d=0.0인데 실제는 도난)
    t_high=25.0,          # 옷 색 거리 >= t_high -> THEFT
    max_samples=12,       # 사람당 옷 샘플 최대 개수
    # ---- 12-01 규칙 수정 (0으로 두면 원래 1차 버전과 같게 동작)
    end_rule=1,           # 1: 영상 끝 처리 A안 (없음이 됐는데 debounce 전에 끝나면 반출로 봄, 놓임 미감지는 UNKNOWN)
    return_sec=1.0,       # >0: TAKEN 뒤 물건 자리에 무언가 이만큼 다시 보이면(근처에 사람 없음) 반출 취소 (N2)
    return_unclear=0,     # 1: 반출 취소(N2)에 '애매함(unclear)'도 셈 (12-01~12-04 동작). 0: 놓일 때 모습(present)이 다시 보일 때만 취소.
                          #   12-05: 사람이 떠난 뒤 그림자 · 조명 변화로 빈 책상이 unclear가 되면 진짜 반출이 취소돼
                          #   도난이 OWNER(큰 감점)로 나왔다. 조금 옮겨 놓은 N2를 놓쳐도 결과는 TAKEN -> 같은 사람 비교라 큰 감점이 아니다.
    roi_refine=1,         # 1: 주인이 떠날 때(OWNER_AWAY) ROI를 맞닿은 변화 덩어리까지 넓혀 다시 잡음
    # ---- 12-04 반출 시각 추정 (0이면 v3처럼 '마지막으로 보인 시각'을 t_take로 냄)
    take_rule=1,          # 1: t_take = (마지막으로 보인 시각 + 빈 책상이 처음 보인 시각) / 2, 단 마지막으로 보인 시각 + take_max 이하
                          #   마지막으로 보인 때 = 손이 덮기 시작한 때(이름), 빈 책상 = 손 · 몸이 빠진 뒤(늦음). 들어 올림은 그 사이.
                          #   12-04 반출 12건(제출 20편): v3는 모두 0.5~1.7초 이름 -> 이 규칙으로 최대 0.7초.
                          #   규칙을 정할 때 안 쓴 test_T1 +0.78초, 교수님 예시 c002 -0.15초.
                          #   (먼저 시험한 '빈 책상 - 0.3초'는 test_T1에서 +1.07초로 실패해 버림)
    take_max=1.5,         # 초, 가린 채 오래 머물 때 상한: 손이 덮고 이 시간 안에는 들었다고 봄 (T5)
                          #   12-04 v4: 1.0 -> 1.5 (Gemini · GPT 교차검증). 1.0은 추정 라벨 c005 한 건에 맞춘 값이었고
                          #   c014 -0.4 -> +0.1, c016 -0.5 -> 0.0초로 나아짐. 반출 12건 모두 ±1초 안(최대 c005 +0.8초)
    end_occluded=1,       # 1: 반출 없이 끝났는데 마지막에 물건 자리가 가려져 있으면 OWNER 대신 UNKNOWN
                          #   (물건이 있다는 걸 확인하지 못한 채 OWNER를 내지 않는다. 12-04 v4, GPT 지적)
    # ---- 상위 판정 (VLM)
    vlm_timeout=4.0,      # 초, 묘사 한 번 기준. 시간 초과는 재시도하지 않음.
                          #   12-01 실측: 묘사 한 번 2.45~2.9초(입력 0.87 + 생성 1.5) -> 규칙 "P95 + 1초"로 4초
    vlm_mask=1,           # 얼굴 대역(상단 6~18%) 가림. 1: 머리가 보이는 클립에서만(사람 박스 대부분이 화면 위 끝에 닿으면 안 가림),
                          #   2: 항상, 0: 안 함.  (12-01: 목부터 찍힌 구도에서 가리면 어깨 단서가 사라져 T1을 same으로 틀림)
    vlm_w=384,            # VLM에 넣는 사람 그림 크기 (가로). 12-01: 384/192/160 모두 입력 252토큰으로 같음
    vlm_h=384,            #                          (세로)  (llama.cpp가 내부에서 크기를 맞춤)
    vlm_short=1,          # 1: JSON 키를 짧게 (생성 토큰 감소)
    vlm_pre=1,            # 1: 주인이 떠날 때(OWNER_AWAY) 주인을 미리 묘사 -> 반출 뒤에는 반출자만 묻는다 (B1에서는 안 함)
    taker_pre=2,          # 반출자 미리 묘사 (12-06, 실시간 판정 지연 단축). 2: 빈 책상이 처음 보일 때 (기본)
                          #   1: 주인이 떠난 뒤 물건이 처음 가려질 때, 0: 안 함 (12-05와 같음).
                          #   반출자 샘플 구간(가리지 않고 보인 마지막 시각 전 3초)은 그때 이미 다 모여 있어서다.
                          #   반출이 확정되면 VLM 입력(대표 크롭 화소 · 얼굴 가림 여부)이 그때와 같을 때만 그 답을 쓰고,
                          #   다르면 지금처럼 다시 묻는다 -> 판정 불변. 같은 입력은 한 번만 묻고, 색으로 바로 결론 날 크롭(P)은 묻지 않는다.
                          #   2가 기본인 이유: 확정 대기(debounce 1초)와 묘사가 겹쳐 확정→판정이 약 1초 줄고, 호출 수는 그대로다.
                          #   1은 손이 가렸다 말았다 할 때마다 다시 묻는데 이미 돌고 있는 요청은 못 멈춰서, 대기가 0~3초로 들쭉날쭉하고 호출이 는다.
    vlm_prompt=3,         # 3: 무늬 설명에 plain 명시(unknown 없음, 최종), 1: 12-01 프롬프트, 2: plain + 모든 속성 unknown 허용
                          #   12-04 실측(P, 20편): v1 12/20, v2 10/20(unknown 남발), v3 10/20.
                          #   SmolVLM2의 무늬 답은 프롬프트에 먼저 적힌 보기를 따른다(v1: 거의 다 stripes, v3: 전부 plain).
                          #   v1이 맞힌 c002 · c014는 이 편향이 두 크롭에서만 갈려서 생긴 것이라 v3(편향 없는 문구)를 쓴다.
    dark_L=30.0,          # 주인 · 반출자 상의 밝기(Lab L 중앙값, 0~100)가 둘 다 이보다 낮으면 VLM same을 믿지 않고 UNKNOWN.
                          #   12-05: 12 -> 30 (Fable · GPT 검토). 개발 23편의 상의 L은 0~3.1 아니면 32.5 이상이라 4~32 어느 값도
                          #   결과가 같다 = 데이터가 정해 주지 않는 값. 정상 노출의 검정 · 남색 옷(L 15~30 추정)까지 막는 쪽을 택함.
                          #   Qwen3-VL-2B 최종 구성에서 same 5건 중 3건이 실제 도난이었다.
                          #   12-04: 장소 2(검은 옷)는 L 0~4라 옷 정보가 거의 없는데 VLM이 c013(도난)을 same이라 해 OWNER가 됨.
                          #   어두울 때 different는 2/2 맞았고 same은 1/2 틀림 -> same(OWNER 확정)만 막는다. 0이면 끔.
    vlm_same=0,           # VLM same일 때 답. 1: OWNER (12-04까지), 0: UNKNOWN (12-05 기본).
                          #   VLM same(2B 모델의 '옷 속성이 모두 같음')은 같은 사람 근거로 약하다: 비슷한 옷의 도난에도 same이 나온다.
                          #   도난을 OWNER로 내는 큰 감점을 피하려고 same은 부분 점수(UNKNOWN)로 둔다. OWNER는 반출이 없을 때(no_take)만 낸다.
                          #   공식 20편 · 교수님 예시에서는 same -> OWNER가 한 번도 없어 결과가 같다.
    same_max_d=10.0,      # 옷 색 차이 d(ΔE)가 이 값 이상이면 VLM same이어도 OWNER로 확정하지 않고 UNKNOWN (0 = 끔).
                          #   12-05: 색 차이가 측정될 만큼 큰데(ΔE 10 = 눈으로 다른 색으로 보이는 정도) VLM이 same이라 답하면
                          #   두 근거가 충돌한다. 도난을 OWNER로 내는 큰 감점보다 UNKNOWN(부분 점수)이 낫다.
                          #   같은 사람(N 유형)의 d는 밝게 찍힌 경우 대부분 7 이하였다. 어두운 옷은 dark_L이 따로 막는다.
    # ---- 12-04 밤 실험용 (기본값은 기존 동작과 같음)
    vlm_enhance=0,        # 1: VLM 입력 크롭만 감마 + CLAHE로 밝힘 (색 거리 계산은 원본)
                          #   12-04 밤: 20편은 T3 2편 추가(15/20)였지만 교수님 예시 ex_c001(같은 사람 N1)의 초록 스웨터를
                          #   gray로 바꿔 오경보 -> 크롭마다 따로 밝혀 같은 옷의 색 답이 갈림. 쓰지 않는다.
    vlm_vote=1,           # 2 이상: 사람마다 크롭 그 수만큼 묘사해 속성별 다수결 (VLM 호출이 그만큼 늘어남)
    vlm_bag_core=1,       # 1: VLM 백팩 차이를 CORE(다르면 THEFT)로. 12-04 밤 Qwen3-VL-2B 실측: 백팩 yes는 가방 멘 c004 · c014뿐,
                          #   N 유형 · 교수님 예시는 모두 no -> T4 2편 추가(P 11 -> 13/20), 오경보 0. SmolVLM2에서는 켜지 말 것(가방 답이 엉터리)
)


# ---------------------------------------------------------------- 작은 도우미
def occluder_differs(g, mask, pmask, roi, obj_ref, info, thr):
    """see_through 가드: ROI 주변에서 실제로 보이는 사람 화소(사람 박스 안 + 배경과 다름)의 밝기가
    물건 밝기와 thr 넘게 다를 때만 True.
    사람 옷이 물건과 비슷한 밝기면(예: 검은 바지 앞의 검은 파우치) '물건이 그대로 보임'과 '옷이 물건을 덮음'을
    구별할 수 없으므로 see_through를 쓰지 않는다. 주변에 사람 화소가 없으면 판단할 근거가 없으니 False."""
    sh, sw = g.shape
    x1, y1, x2, y2 = roi
    w, h = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = max(0, x1 - w), max(0, y1 - h), min(sw, x2 + w), min(sh, y2 + h)
    ring = (pmask[Y1:Y2, X1:X2] > 0) & (mask[Y1:Y2, X1:X2] > 0)
    ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False            # ROI 안은 빼고 주변만
    if ring.sum() < 20:
        return False
    person_v = float(np.median(g[Y1:Y2, X1:X2][ring]))
    obj_v = float(np.median(obj_ref[info]))
    return abs(person_v - obj_v) > thr


def taker_crops(hist, roi_full, t_clear, t_seen, near_px):
    """반출자 옷 샘플: 물건이 가리지 않고 보인 마지막 시각(t_clear) 전 3초 동안 ROI에 가장 가까운 사람.
    사람이 물건 뒤에 오래 서 있으면(see_through) 그 구간이 기록(최근 10초) 밖으로 나가 샘플이 모자랄 수 있다.
    그때만 see_through를 포함한 마지막 시각(t_seen) 전 3초로 보충한다."""
    crops, tid = nearest_crops(hist, roi_full, t_clear - 3.0, t_clear - 0.1, near_px)
    if len(crops) < 3 and t_seen > t_clear:
        c2, tid2 = nearest_crops(hist, roi_full, t_seen - 3.0, t_seen - 0.1, near_px)
        if len(c2) > len(crops):
            crops, tid = c2, tid2
    return crops, tid


def crop_key(img):
    """VLM 입력 크롭 화소 그대로의 지문(md5 앞 12자리). 미리 묘사한 입력과 확정 때 입력이 같은지 비교한다 (taker_pre).
    vlm_vote(크롭 여러 장)면 장마다 이어서 계산한다."""
    h = hashlib.md5()
    for c in (img if isinstance(img, (list, tuple)) else [img]):
        h.update(str(c.shape).encode())
        h.update(np.ascontiguousarray(c).tobytes())
    return h.hexdigest()[:12]


def pre_needs_vlm(owner_crops, tcrops, p, mode, torso):
    """반출자 미리 묘사를 할지: 지금 이 반출자 크롭으로 반출이 확정되면 S3가 VLM을 부르는지 (S3와 같은 계산).
    옷 샘플이 모자라거나 P에서 색으로 바로 결론 나면 묻지 않는다. 판정에는 쓰지 않으므로 어긋나도 호출 수만 달라진다."""
    if mode == 'B1':
        return False
    fo, ft = color_feature(owner_crops), color_feature(tcrops)
    if fo is None or ft is None:
        return False
    if mode == 'B3':
        return True
    d_up = float(np.linalg.norm(fo[0] - ft[0])); d_lo = float(np.linalg.norm(fo[1] - ft[1]))
    d = d_up if torso else max(d_up, d_lo)
    return p['t_low'] <= d < p['t_high']


def take_time(t_seen, t_absent, p):
    """반출 시각. t_seen = 마지막으로 보인 순간 바로 다음 프레임, t_absent = 빈 책상이 처음 보인 시각."""
    if not p.get('take_rule') or t_absent is None:
        return t_seen
    return max(t_seen, min((t_seen + t_absent) / 2, t_seen + p['take_max']))


def box_dist(a, b):
    """두 박스(x1,y1,x2,y2) 사이 최소 거리 (겹치면 0)"""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def lab_parts(crop):
    """사람 크롭 -> (상의 Lab 중앙값, 하의 Lab 중앙값). 얼굴(위쪽)과 가장자리 배경은 뺀다."""
    h, w = crop.shape[:2]
    if h < 40 or w < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    c0, c1 = int(w * 0.25), int(w * 0.75)
    up = lab[int(h * 0.20):int(h * 0.50), c0:c1].reshape(-1, 3)
    lo = lab[int(h * 0.58):int(h * 0.90), c0:c1].reshape(-1, 3)
    if len(up) < 20 or len(lo) < 20:
        return None
    return np.median(up, axis=0), np.median(lo, axis=0)


def color_feature(crops):
    feats = [f for f in (lab_parts(c) for c in crops) if f is not None]
    if not feats:
        return None
    up = np.median(np.stack([f[0] for f in feats]), axis=0)
    lo = np.median(np.stack([f[1] for f in feats]), axis=0)
    return up, lo


def representative(crops):
    """옷 색(Lab) 특징이 묶음의 중앙값에 가장 가까운 크롭 = 가장 전형적인 모습.
    팔을 뻗거나 몸을 숙여 물건 · 책상이 많이 섞인 순간은 중앙값에서 멀어 덜 뽑힌다 (VLM 입력용)."""
    pairs = [(c, f) for c, f in ((c, lab_parts(c)) for c in crops) if f is not None]
    if not pairs:
        return crops[len(crops) // 2] if crops else None
    mu = np.median(np.stack([f[0] for _, f in pairs]), axis=0)
    ml = np.median(np.stack([f[1] for _, f in pairs]), axis=0)
    return min(pairs, key=lambda cf: np.linalg.norm(cf[1][0] - mu) + np.linalg.norm(cf[1][1] - ml))[0]


def representatives(crops, k):
    """중앙값에 가까운 순으로 k장 (붙어 있는 프레임은 피해서 서로 다른 순간을 고름). vlm_vote용."""
    pairs = [(i, c, f) for i, (c, f) in enumerate((c, lab_parts(c)) for c in crops) if f is not None]
    if not pairs:
        return crops[:k]
    mu = np.median(np.stack([f[0] for _, _, f in pairs]), axis=0)
    ml = np.median(np.stack([f[1] for _, _, f in pairs]), axis=0)
    order = sorted(pairs, key=lambda t: np.linalg.norm(t[2][0] - mu) + np.linalg.norm(t[2][1] - ml))
    picked = []
    for i, c, _ in order:
        if all(abs(i - j) >= 2 for j, _ in picked):
            picked.append((i, c))
        if len(picked) == k:
            break
    for i, c, _ in order:                          # 간격 조건으로 모자라면 가까운 순으로 채움
        if len(picked) == k:
            break
        if all(i != j for j, _ in picked):
            picked.append((i, c))
    return [c for _, c in picked]


def vlm_input(crops, p):
    """VLM에 넣을 크롭: vlm_vote가 1이면 대표 1장, 2 이상이면 그 수만큼 (vlm_judge가 속성별 다수결)."""
    k = int(p.get('vlm_vote', 1))
    return representative(crops) if k <= 1 else representatives(crops, k)


def nearest_crops(hist, roi, t0, t1, near_px, shape=None):
    """[t0, t1) 구간의 각 시점에서 물건 자리(ROI)에 가장 가까운 사람의 크롭을 모은다.
    한 번에 한 명씩 등장하는 촬영 규칙을 쓰므로, 추적 ID가 끊겨도 같은 사람을 모을 수 있다.
    shape(기본 P['crop_shape'])가 1이면 가로가 더 길거나 구간 중앙값 넓이의 40% 미만인 크롭(몸 일부)도 후순위."""
    if shape is None:
        shape = P.get('crop_shape', 0)
    cand, ids = [], []
    for (ht, lst) in hist:
        if not (t0 <= ht < t1) or not lst:
            continue
        pid, pbox, _, crop = min(lst, key=lambda e: box_dist(e[1], roi))
        if box_dist(pbox, roi) < near_px and crop is not None:
            cand.append(crop); ids.append(pid)
    med = float(np.median([c[0].shape[0] * c[0].shape[1] for c in cand])) if cand else 0.0
    whole, cut = [], []
    for img, is_cut in cand:
        h, w = img.shape[:2]
        bad = is_cut or (shape and (h < w or h * w < 0.4 * med))
        (cut if bad else whole).append(img)
    # 화면 끝에 잘리지 않은(몸 전체인) 모습을 우선 쓰고, 그런 샘플이 부족하면 잘린 모습도 쓴다
    out = whole if len(whole) >= 3 else whole + cut
    return out, (max(set(ids), key=ids.count) if ids else None)


# ---------------------------------------------------------------- S1: 사람 검출 · 추적
class PersonTracker:
    """YOLO 사람 검출 + 간단한 IoU 추적.
    (ultralytics 추적기는 lap 패키지가 필요해서 쓰지 않는다. 주인/타인 구분은 ID가 아니라 옷으로 하므로 이 정도면 충분)"""
    def __init__(self, model_path, conf, iou_thr=0.3, max_gap=1.0):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf, self.iou_thr, self.max_gap = conf, iou_thr, max_gap
        self.tracks = {}            # id -> (box, 마지막으로 본 시각)
        self.next_id = 1
        self.calls, self.sec = 0, 0.0

    def detect(self, frame):
        r = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=640, verbose=False)[0]
        b = r.boxes
        if b is None or not len(b):
            return []
        return [([float(v) for v in xy], float(cf)) for xy, cf in zip(b.xyxy.tolist(), b.conf.tolist())]

    def __call__(self, frame, t):
        t0 = time.perf_counter()
        dets = self.detect(frame)
        self.calls += 1
        self.sec += time.perf_counter() - t0
        # 오래 안 보인 트랙은 지운다 (퇴장한 사람이 나중에 들어온 사람과 이어지지 않게)
        self.tracks = {k: v for k, v in self.tracks.items() if t - v[1] <= self.max_gap}
        pairs = sorted(((iou(d[0], tb[0]), di, tid) for di, d in enumerate(dets)
                        for tid, tb in self.tracks.items()), reverse=True)
        assign, used_t = {}, set()
        for v, di, tid in pairs:
            if v < self.iou_thr:
                break
            if di in assign or tid in used_t:
                continue
            assign[di] = tid
            used_t.add(tid)
        out = []
        for di, (box, cf) in enumerate(dets):
            tid = assign.get(di)
            if tid is None:
                tid, self.next_id = self.next_id, self.next_id + 1
            self.tracks[tid] = (box, t)
            out.append(dict(id=tid, box=box, conf=cf))
        return out


# ---------------------------------------------------------------- 메인 처리
def process(clip, tracker, out_dir, p=P, save_video=False, mode='P', vlm_url=None):
    """mode: B1 = 경량 판정만, P = 경량 판정이 애매할 때만 VLM, B3 = 반출마다 VLM"""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f'[오류] 영상을 열 수 없습니다: {clip}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sw = p['small_w']; sh = int(round(H * sw / W)); sc = W / sw
    area_small = sw * sh
    near_px = p['near'] * W
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def small_gray(f):
        g = cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0)

    # ---- 배경: 시작 빈 화면 구간의 중앙값
    bg_frames, bg_person, idx = [], [], 0
    has_person = False
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = idx / fps
        if p['bg_start'] <= t <= p['bg_end']:
            if p['bg_person_free'] and len(bg_frames) % 3 == 0:
                # 3프레임마다 YOLO로 사람 확인 (그 사이 프레임은 직전 결과를 따름)
                t1 = time.perf_counter()
                has_person = bool(tracker.detect(f))
                tracker.calls += 1; tracker.sec += time.perf_counter() - t1
            bg_frames.append(small_gray(f)); bg_person.append(has_person)
        idx += 1
        if t > p['bg_end']:
            break
    if not bg_frames:
        raise SystemExit('[오류] 배경 구간 프레임이 없습니다 (영상이 너무 짧음).')
    free = [g0 for g0, hp in zip(bg_frames, bg_person) if not hp]
    bg_used = free if (any(bg_person) and len(free) >= p['bg_min_frames']) else bg_frames
    bg = np.median(np.stack(bg_used), axis=0).astype(np.uint8)
    bg_info = dict(event='background', t=round(p['bg_end'], 2), frames=len(bg_frames), person_frames=int(sum(bg_person)), used=len(bg_used))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(out_dir / 'debug.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    state = 'EMPTY'
    events, rows = [bg_info] if bg_info['person_frames'] else [], []
    persons, last_persons_t = [], -1.0
    hist = deque()                       # (t, [(id, box, dist, crop)]) 최근 10초, ROI 근처 사람 크롭 보관
    cand_box, cand_since = None, None
    roi_small = roi_full = None
    obj_ref = bg_roi = info = None       # 놓일 때 물건 모습 · 같은 자리 배경 · 물건을 구분할 수 있는 픽셀
    owner = None                         # dict(id, crops)
    near_last_t = None
    last_present_t = None
    last_clear_t = None                  # 사람 박스에 가리지 않고 물건이 보인 마지막 시각 (반출자 옷 샘플 기준)
    absent_since = None
    t_away = None                        # 주인이 떠난(OWNER_AWAY) 시각 (place_cancel용)
    cancelled = False                    # 놓임 취소가 한 번이라도 있었는지 (결과 path 표시용)
    see_last = False                     # 마지막 프레임의 '있음'이 see_through로 나온 것인지 (영상 끝 처리용)
    t_absent = None
    roi_status, frac_obj, frac_bg = '', -1.0, -1.0
    t_take = t_seen = None
    taker = None
    back_since = None                    # TAKEN 뒤 물건 자리에 무언가 다시 보이기 시작한 시각 (N2 취소용)
    n_box, n_top_cut = 0, 0              # ROI 근처 사람 박스 수, 그중 화면 위 끝에 닿은(머리가 잘린) 수 -> 얼굴 가림 여부
    n_tb_cut = 0                         # 그중 위 · 아래 끝에 모두 닿은 수 -> 상체만 보이는 구도 (torso_low)
    owner_attr, owner_vlm_sec, vlm_calls = None, None, 0   # 미리 묘사한 주인 옷 속성 (vlm_pre)
    tpre = {}                            # 반출자 미리 묘사 답 (taker_pre): (크롭 지문, 얼굴 가림) -> (속성, timings, 입력 그림)
    tpre_calls, tpre_sec, tpre_used = 0, 0.0, 0
    was_clear = False                    # 직전 프레임에 물건이 가리지 않고 보였는지 (taker_pre=1: '처음 가려짐' 찾기)

    def vlm_mask_now():
        head_visible = n_box > 0 and n_top_cut < 0.5 * n_box
        return p['vlm_mask'] == 2 or (p['vlm_mask'] == 1 and head_visible)

    def taker_pre_describe(t):
        """반출이 지금 확정된다면 S3가 쓸 반출자 VLM 입력을 미리 묻는다 (taker_pre, 반출 확정 때와 같은 함수 · 같은 설정).
        오프라인은 판정이 시각과 무관해 여기서 바로(동기) 묻는다: 실시간이 부르는 만큼 호출 수를 그대로 센다."""
        nonlocal tpre_calls, tpre_sec, vlm_calls
        tcrops, _ = taker_crops(hist, roi_full, last_clear_t + 1.0 / fps, last_present_t + 1.0 / fps, near_px)
        tcrops = tcrops[-p['max_samples']:]
        torso = bool(p['torso_low'] and n_box and n_tb_cut >= 0.5 * n_box)
        if not tcrops or not owner or not pre_needs_vlm(owner['crops'], tcrops, p, mode, torso):
            return
        tin, mk = vlm_input(tcrops, p), vlm_mask_now()
        key = (crop_key(tin), mk)
        if key in tpre:
            return                                   # 같은 입력은 다시 묻지 않는다
        from vlm_judge import describe
        t1 = time.perf_counter()
        a, _, tries, tm, img = describe(tin, url=vlm_url, timeout=p['vlm_timeout'], mask=mk, size=(p['vlm_w'], p['vlm_h']),
                                        short=bool(p['vlm_short']), prompt_v=p['vlm_prompt'], enh=bool(p['vlm_enhance']))
        tpre_sec += time.perf_counter() - t1
        tpre_calls += tries
        vlm_calls += tries
        if a is not None:                            # 실패한 답은 두지 않는다 (확정 때 다시 물음 = 지금과 같음)
            tpre[key] = (a, tm, img)
        events.append(dict(event='taker_described' if a else 'taker_describe_fail', t=round(t, 2), key=key[0]))
    s0_sec = 0.0
    t_wall0 = time.perf_counter()
    n = 0

    def save_event(name, frame, t):
        vis = draw(frame, t)
        cv2.imwrite(str(out_dir / f'event_{name}.jpg'), vis)
        events.append(dict(event=name, t=round(t, 2)))

    def draw(frame, t, text=None):
        vis = frame.copy()
        for q in persons:
            x1, y1, x2, y2 = map(int, q['box'])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, f"id{q['id']}", (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if roi_full is not None:
            x1, y1, x2, y2 = map(int, roi_full)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.rectangle(vis, (0, 0), (W, 36), (0, 0, 0), -1)
        label = text or (f'{t:5.1f}s  {state}' + (f'  roi={roi_status} obj={frac_obj:.2f} bg={frac_bg:.2f}'
                                                     if state in ('PLACED', 'OWNER_AWAY') else ''))
        cv2.putText(vis, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return vis

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1

        # ---------------- S0
        t0 = time.perf_counter()
        g = small_gray(frame)
        mask = (cv2.absdiff(g, bg) > p['diff_thr']).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        outside = mask.copy()
        if roi_small is not None:
            x1, y1, x2, y2 = roi_small
            outside[y1:y2, x1:x2] = 0
        change_out = float(outside.mean())
        gate = change_out > p['gate_min']
        s0_sec += time.perf_counter() - t0

        # ---------------- S1 (게이트 + stride)
        if gate and (n - 1) % p['stride'] == 0:
            persons = tracker(frame, t)
            last_persons_t = t
        elif not gate:
            persons = []
        elif t - last_persons_t > p['stride'] * 2 / fps:
            persons = []

        # 사람 영역 마스크(작은 해상도, 그림자 포함 여유)
        pmask = np.zeros_like(mask)
        for q in persons:
            x1, y1, x2, y2 = q['box']
            mx, my = (x2 - x1) * 0.10, (y2 - y1) * 0.05
            cv2.rectangle(pmask, (int((x1 - mx) / sc), int((y1 - my) / sc)),
                          (int((x2 + mx) / sc), int((y2 + my) / sc)), 1, -1)

        # ROI 근처 사람 크롭을 기록 (주인 · 반출자 옷 샘플용)
        if persons and (n - 1) % p['stride'] == 0:
            ref = roi_full if roi_full is not None else (
                [v * sc for v in cand_box] if cand_box is not None else None)
            near_list = []
            for q in persons:
                d = box_dist(q['box'], ref) if ref is not None else 0.0
                if ref is None or d < near_px * 1.5:
                    x1, y1, x2, y2 = [int(round(v)) for v in q['box']]
                    cut = x1 <= p['edge_px'] or x2 >= W - p['edge_px']
                    n_box += 1
                    n_top_cut += int(y1 <= p['edge_px'])
                    n_tb_cut += int(y1 <= p['edge_px'] and y2 >= H - p['edge_px'])   # 위 · 아래 모두 잘림 = 상체만 보임
                    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
                    crop = (frame[y1:y2, x1:x2].copy(), cut) if (x2 > x1 and y2 > y1) else None
                    near_list.append((q['id'], q['box'], d, crop))
            hist.append((t, near_list))
        while hist and t - hist[0][0] > 10.0:
            hist.popleft()

        # ---------------- S2 상태기계
        if state == 'EMPTY':
            obj = (mask & (1 - pmask)).astype(np.uint8)
            num, lab, stats, _ = cv2.connectedComponentsWithStats(obj, 8)
            best = None
            for i in range(1, num):
                x, y, w, h, a = stats[i]
                if a < p['min_obj_area'] * area_small or a > p['max_obj_area'] * area_small:
                    continue
                if x <= 1 or y <= 1 or x + w >= sw - 1 or (y + h >= sh - 1 and not p['edge_bottom']):
                    continue                                 # 화면 가장자리에 붙은 것은 들어오는 사람 등 (아래 끝은 edge_bottom)
                if best is None or a > best[4]:
                    best = (x, y, x + w, y + h, a)
            if best is not None:
                b = best[:4]
                if cand_box is not None and iou(b, cand_box) > 0.5:
                    if t - cand_since >= p['place_sec']:
                        x1, y1, x2, y2 = cand_box
                        roi_small = (max(0, x1 - 1), max(0, y1 - 1), min(sw, x2 + 1), min(sh, y2 + 1))
                        roi_full = [v * sc for v in roi_small]
                        rx1, ry1, rx2, ry2 = roi_small
                        obj_ref = g[ry1:ry2, rx1:rx2].astype(np.int16)
                        bg_roi = bg[ry1:ry2, rx1:rx2].astype(np.int16)
                        info = np.abs(obj_ref - bg_roi) > p['diff_thr']
                        state = 'PLACED'
                        # 주인: 물건이 생긴 뒤 ROI에 가장 가까웠던 사람
                        best_q = None
                        for (ht, lst) in hist:
                            if ht < cand_since - 2.0:
                                continue
                            for (pid, pbox, _, crop) in lst:
                                d = box_dist(pbox, roi_full)
                                if best_q is None or d < best_q[0]:
                                    best_q = (d, pid)
                        # 주인 옷 샘플: 물건을 내려놓은 뒤(빈손) ROI에 가장 가까운 사람
                        crops, _ = nearest_crops(hist, roi_full, cand_since + 0.3, t + 1e-6, near_px)
                        if len(crops) < 3:
                            # 주인이 놓자마자 떠나면 놓은 뒤 샘플이 거의 없다 (12-01 c001: 0장, c002: 1장).
                            # 놓기 직전 3초 샘플로 보충한다. 들고 있던 물건이 섞일 수 있어 후순위(앞쪽)에 둔다.
                            before, _ = nearest_crops(hist, roi_full, cand_since - 3.0, cand_since + 0.3, near_px)
                            crops = before + crops
                        owner = dict(id=best_q[1] if best_q else None, crops=crops[-p['max_samples']:])
                        near_last_t = t
                        last_present_t = last_clear_t = t
                        was_clear = True
                        save_event('placed', frame, t)
                else:
                    cand_box, cand_since = b, t
            else:
                cand_box, cand_since = None, None

        elif state in ('PLACED', 'OWNER_AWAY') or (state == 'TAKEN' and p['return_sec'] > 0):
            # 물건 자리의 '물건을 구분할 수 있는 픽셀' 중 사람에 가려지지 않은 것만 본다.
            #   놓일 때 물건 모습과 같으면 present, 빈 배경과 같으면 absent,
            #   둘 다 아니면(팔 · 그림자 · 손) unclear, 너무 많이 가려지면 occluded
            rx1, ry1, rx2, ry2 = roi_small
            cur = g[ry1:ry2, rx1:rx2].astype(np.int16)
            vis_px = info & (pmask[ry1:ry2, rx1:rx2] == 0)
            n_info = int(info.sum())
            see_now = False                      # 이번 프레임의 '있음'이 see_through로 나온 것인지
            if n_info == 0 or vis_px.sum() < p['vis_min'] * n_info:
                status, frac_obj, frac_bg = 'occluded', -1.0, -1.0
                if p['see_through'] and n_info > 0 and absent_since is None:
                    # 빈 책상을 한 번 본 뒤(absent_since)에는 '박스 너머로 보임'을 믿지 않는다:
                    #   see_through는 반출 시각만 늦추고, 없어진 물건을 되살려 OWNER로 가게 하지 않는다.
                    fo = float((np.abs(cur - obj_ref) <= p['diff_thr'])[info].mean())
                    if fo >= p['see_frac'] and occluder_differs(g, mask, pmask, roi_small, obj_ref, info, p['diff_thr']):
                        status, frac_obj = 'present', fo   # 박스는 덮었지만 물건은 그대로 보임 (사람이 물건 뒤에 섬)
                        see_now = True
            else:
                frac_obj = float((np.abs(cur - obj_ref) <= p['diff_thr'])[vis_px].mean())
                frac_bg = float((np.abs(cur - bg_roi) <= p['diff_thr'])[vis_px].mean())
                if frac_obj >= p['present_frac']:
                    status = 'present'
                elif frac_bg >= p['absent_frac']:
                    status = 'absent'
                else:
                    status = 'unclear'
            roi_status = status
            see_last = see_now

            near_now = [q for q in persons if box_dist(q['box'], roi_full) < near_px]

            if state == 'TAKEN':
                # N2: 반출 확정 뒤에도 물건 자리를 본다. 근처에 사람이 없는데 빈 책상이 아닌 모습
                #     (놓일 때 모습 = present, return_unclear=1이면 조금 옮겨 놓음 = unclear도)이 return_sec 이상 이어지면 취소한다.
                if (status == 'present' or (status == 'unclear' and p['return_unclear'])) and not near_now:
                    if back_since is None:
                        back_since = t
                    if t - back_since >= p['return_sec']:
                        state = 'OWNER_AWAY'
                        save_event('returned', frame, t)
                        t_take = t_seen = t_absent = taker = None
                        absent_since, back_since = None, None
                        last_present_t = last_clear_t = t
                        was_clear = True
                else:
                    back_since = None
                rows.append(dict(t=round(t, 3), change_out=round(change_out, 4), gate=int(gate),
                                 n_person=len(persons), state=state, roi=status,
                                 frac_obj=round(frac_obj, 2), frac_bg=round(frac_bg, 2)))
                if writer is not None:
                    writer.write(draw(frame, t))
                continue

            if near_now:
                near_last_t = t

            # 주인 옷 샘플 추가 (PLACED 동안 ROI에 가장 가까운 사람)
            if state == 'PLACED' and owner and len(owner['crops']) < p['max_samples'] and hist and hist[-1][0] == t:
                c, _ = nearest_crops([hist[-1]], roi_full, t, t + 1e-6, near_px)
                owner['crops'] += c

            if state == 'PLACED' and t - near_last_t >= p['away_sec']:
                state = 'OWNER_AWAY'
                t_away = t
                if p['roi_refine'] and status == 'present':
                    # 놓임 확정 순간에는 주인이 물건 일부를 가려 ROI가 물건 일부만 덮을 수 있다.
                    # 주인이 떠난 지금, ROI와 맞닿은 변화 덩어리(사람 제외)를 합쳐 ROI와 기준 모습을 다시 잡는다.
                    x1, y1, x2, y2 = roi_small
                    m = (mask & (1 - pmask)).astype(np.uint8)
                    num, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
                    nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                    for i in range(1, num):
                        x, y, w, h, a = stats[i]
                        if x > x2 + 1 or x + w < x1 - 1 or y > y2 + 1 or y + h < y1 - 1:
                            continue                     # ROI와 맞닿지 않은 덩어리
                        if a > p['max_obj_area'] * area_small:
                            continue                     # 너무 큰 덩어리(조명 변화 등)
                        nx1, ny1, nx2, ny2 = min(nx1, x), min(ny1, y), max(nx2, x + w), max(ny2, y + h)
                    new = (max(0, nx1 - 1), max(0, ny1 - 1), min(sw, nx2 + 1), min(sh, ny2 + 1))
                    new_area = (new[2] - new[0]) * (new[3] - new[1])
                    old_area = max(1, (x2 - x1) * (y2 - y1))
                    ratio = new_area / old_area
                    too_wide = p['refine_max'] > 0 and ratio > p['refine_max']
                    if new != roi_small and too_wide:
                        events.append(dict(event='roi_refine_skipped', t=round(t, 2), ratio=round(ratio, 2)))
                    if new != roi_small and new_area <= 2 * p['max_obj_area'] * area_small and not too_wide:
                        roi_small = new
                        roi_full = [v * sc for v in roi_small]
                        rx1, ry1, rx2, ry2 = roi_small
                        obj_ref = g[ry1:ry2, rx1:rx2].astype(np.int16)
                        bg_roi = bg[ry1:ry2, rx1:rx2].astype(np.int16)
                        info = np.abs(obj_ref - bg_roi) > p['diff_thr']
                        events.append(dict(event='roi_refined', t=round(t, 2), ratio=round(ratio, 2)))
                save_event('owner_away', frame, t)
                if p['vlm_pre'] and mode != 'B1' and owner and owner['crops']:
                    # 주인이 떠난 지금 주인 옷을 미리 묘사해 둔다 (반출 뒤 판정 지연을 묘사 한 번으로 줄임)
                    from vlm_judge import describe
                    t1 = time.perf_counter()
                    owner_attr, _, tries, _, oimg = describe(
                        vlm_input(owner['crops'], p), url=vlm_url, timeout=p['vlm_timeout'], mask=vlm_mask_now(),
                        size=(p['vlm_w'], p['vlm_h']), short=bool(p['vlm_short']), prompt_v=p['vlm_prompt'],
                        enh=bool(p['vlm_enhance']))
                    owner_vlm_sec = round(time.perf_counter() - t1, 2)
                    vlm_calls += tries
                    cv2.imwrite(str(out_dir / 'vlm_owner.jpg'), oimg)
                    events.append(dict(event='owner_described' if owner_attr else 'owner_describe_fail', t=round(t, 2)))

            # 반출자 미리 묘사 (taker_pre): 반출은 주인이 떠난 뒤(OWNER_AWAY)에만 확정되므로 그때만 본다
            clear_now = status == 'present' and not see_now
            if p['taker_pre'] and mode != 'B1' and state == 'OWNER_AWAY' and last_clear_t is not None and (
                    (p['taker_pre'] == 1 and was_clear and not clear_now) or
                    (p['taker_pre'] == 2 and status == 'absent' and absent_since is None)):
                taker_pre_describe(t)
            was_clear = clear_now

            if status == 'present':
                last_present_t, absent_since = t, None
                if not see_now:
                    last_clear_t = t
            elif status == 'absent':
                if absent_since is None:
                    absent_since = t
                if t - absent_since >= p['debounce'] and p['place_cancel'] and (t_away is None or absent_since < t_away):
                    # 주인이 떠나기 전에 없어지기 시작함 -> 반출이 아니라 놓임 취소. 처음부터 다시 찾는다.
                    events.append(dict(event='place_cancelled', t=round(t, 2), placed_absent=round(absent_since, 2)))
                    state = 'EMPTY'; cancelled = True
                    cand_box = cand_since = None
                    roi_small = roi_full = None
                    obj_ref = bg_roi = info = None
                    owner = owner_attr = None
                    owner_vlm_sec = None
                    near_last_t = last_present_t = last_clear_t = absent_since = t_away = None
                    tpre.clear()                     # 놓임이 바뀌면 미리 묘사한 답도 버린다
                elif t - absent_since >= p['debounce']:
                    state = 'TAKEN'
                    # t_seen = 물건이 마지막으로 확실히 보인 순간 바로 다음 (손이 물건을 덮기 시작한 때)
                    t_seen = last_present_t + 1.0 / fps
                    t_absent = absent_since
                    t_take = take_time(t_seen, t_absent, p)
                    # 반출자 옷 샘플: 물건을 집기 전(빈손) 3초 동안 ROI에 가장 가까운 사람 (take_rule과 무관).
                    #   기준은 사람에 가리지 않고 물건이 보인 마지막 시각(last_clear_t). see_through로 늘어난 '있음' 시간은
                    #   반출자가 물건 앞에 와 있는 때라 옷 샘플 구간은 원래대로 둔다.
                    crops, tid = taker_crops(hist, roi_full, last_clear_t + 1.0 / fps, t_seen, near_px)
                    taker = dict(id=tid, crops=crops[-p['max_samples']:])
                    save_event('taken', frame, t)

        rows.append(dict(t=round(t, 3), change_out=round(change_out, 4), gate=int(gate),
                         n_person=len(persons), state=state, roi=roi_status if state in ('PLACED', 'OWNER_AWAY') else '',
                         frac_obj=round(frac_obj, 2), frac_bg=round(frac_bg, 2)))
        if writer is not None:
            writer.write(draw(frame, t))

    cap.release()
    if writer is not None:
        writer.release()

    # ---------------- 영상 끝 처리 (A안, end_rule=1)
    #   물건이 '없음'이 됐는데 debounce를 채우기 전에 영상이 끝나면 반출로 본다.
    #   단 마지막 상태가 가려짐(occluded)이면 확인할 수 없으므로 UNKNOWN.
    note = ''
    if p['end_rule'] and state in ('PLACED', 'OWNER_AWAY') and absent_since is not None:
        if p['place_cancel'] and (t_away is None or absent_since < t_away):
            events.append(dict(event='place_cancelled', t=round(t, 2), placed_absent=round(absent_since, 2)))
            state = 'EMPTY'; cancelled = True  # 주인이 떠나기 전에 없어진 채 끝남 -> 놓임 취소 (UNKNOWN)
        elif roi_status == 'occluded':
            note = 'end_occluded'
        else:
            state = 'TAKEN'
            t_seen = last_present_t + 1.0 / fps
            t_absent = absent_since
            t_take = take_time(t_seen, t_absent, p)
            crops, tid = taker_crops(hist, roi_full, last_clear_t + 1.0 / fps, t_seen, near_px)
            taker = dict(id=tid, crops=crops[-p['max_samples']:])
            events.append(dict(event='taken_at_end', t=round(t, 2)))
            note = 'taken_at_end'
    elif p['end_occluded'] and state in ('PLACED', 'OWNER_AWAY') and (roi_status == 'occluded' or see_last):
        # 한 번도 '없음'을 못 봤지만 가려진 채 끝남 -> 물건이 있다고 확인 못 함.
        # see_through로 '있음'인 채 끝나도 같다 (사람 박스가 덮고 있어 확실하지 않음 -> OWNER로 내지 않는다)
        note = 'end_occluded'

    # ---------------- S3 경량 판정
    res = dict(clip=Path(clip).name, frames=n, fps=round(fps, 2), events=events,
               t_take=round(t_take, 2) if t_take is not None else None,
               t_absent=round(t_absent, 2) if t_absent is not None else None,
               t_seen=round(t_seen, 2) if t_seen is not None else None)
    if p['end_rule'] and state == 'EMPTY':
        if cancelled:
            res.update(answer='UNKNOWN', path='place_cancelled', reason='놓임을 잡았지만 주인이 떠나기 전에 없어져 취소됨')
        else:
            res.update(answer='UNKNOWN', path='no_place', reason='물건 놓임을 감지하지 못함')
    elif note == 'end_occluded':
        res.update(answer='UNKNOWN', path='end_occluded', reason='영상이 끝날 때 물건 자리가 가려져 있어 확인할 수 없음')
    elif state != 'TAKEN':
        res.update(answer='OWNER', path='no_take', reason='반출 이벤트 없음 (물건이 남아 있거나 놓임 감지 실패)')
    else:
        fo = color_feature(owner['crops']) if owner else None
        ft = color_feature(taker['crops']) if taker else None
        for i, c in enumerate((owner or {}).get('crops', [])[:6]):
            cv2.imwrite(str(out_dir / f'owner_{i}.jpg'), c)
        for i, c in enumerate((taker or {}).get('crops', [])[:6]):
            cv2.imwrite(str(out_dir / f'taker_{i}.jpg'), c)
        if fo is None or ft is None:
            res.update(answer='UNKNOWN', path='no_feature', reason='주인 또는 반출자 옷 샘플 부족',
                       owner_samples=len((owner or {}).get('crops', [])),
                       taker_samples=len((taker or {}).get('crops', [])))
        else:
            d_up = float(np.linalg.norm(fo[0] - ft[0])); d_lo = float(np.linalg.norm(fo[1] - ft[1]))
            torso = bool(p['torso_low'] and n_box and n_tb_cut >= 0.5 * n_box)
            d = d_up if torso else max(d_up, d_lo)    # 상체만 보이는 구도에서는 하의 구간을 믿지 않는다 (torso_low)
            dark = p['dark_L'] > 0 and fo[0][0] < p['dark_L'] and ft[0][0] < p['dark_L']   # 상의 L 중앙값 (0~100)
            res.update(d_up=round(d_up, 1), d_low=round(d_lo, 1), d=round(d, 1), torso=int(torso),
                       owner_L=round(float(fo[0][0]), 1), taker_L=round(float(ft[0][0]), 1),
                       owner_samples=len(owner['crops']), taker_samples=len(taker['crops']))
            # 경량 판정
            if d >= p['t_high']:
                light = 'THEFT'
            elif d < p['t_low']:
                light = 'OWNER'
            else:
                light = 'UNKNOWN'                      # 애매 구간
            call_vlm = (mode == 'B3') or (mode == 'P' and light == 'UNKNOWN')
            if not call_vlm:
                res.update(answer=light, path='fast' if light != 'UNKNOWN' else 'escalate',
                           reason='' if light != 'UNKNOWN' else '애매 구간 (B1이라 상위 판정 안 함)')
            else:
                from vlm_judge import judge
                mask = vlm_mask_now()
                tin = vlm_input(taker['crops'], p)
                tkey = crop_key(tin)
                # taker_pre: 미리 묘사한 입력과 크롭 화소 · 얼굴 가림이 모두 같을 때만 그 답을 쓴다 (다르면 지금처럼 묻는다)
                pre = tpre.get((tkey, mask))
                v = judge(vlm_input(owner['crops'], p), tin, url=vlm_url,
                          timeout=p['vlm_timeout'], mask=mask, save_path=out_dir / 'vlm_input.jpg',
                          owner_attr=owner_attr, size=(p['vlm_w'], p['vlm_h']), short=bool(p['vlm_short']),
                          prompt_v=p['vlm_prompt'], enh=bool(p['vlm_enhance']), bag_core=bool(p['vlm_bag_core']),
                          taker_pre=pre)
                vlm_calls += v['tries']
                tpre_used = int(bool(v.get('taker_reused')))
                res.update(vlm_match=v['match'], vlm_cue=v['cue'], vlm_sec=v['sec'], vlm_tries=v['tries'],
                           vlm_error=v['error'], vlm_prompt_n=v['prompt_n'], vlm_masked=mask,
                           vlm_owner_attr=v.get('owner_attr'), vlm_taker_attr=v.get('taker_attr'), vlm_taker_key=tkey,
                           head_cut_ratio=round(n_top_cut / n_box, 2) if n_box else None)
                if v['match'] == 'same' and dark:
                    # 둘 다 너무 어두워 옷 정보가 없다 -> 같은 사람이라고 확정하지 않는다 (도난을 OWNER로 내는 큰 감점 방지)
                    res.update(answer='UNKNOWN', path='vlm_dark', reason='VLM same이지만 두 사람 상의가 너무 어두움')
                elif v['match'] == 'same' and p['same_max_d'] > 0 and d >= p['same_max_d']:
                    # 색 차이는 큰데 VLM은 같다고 함 -> 근거 충돌, OWNER로 확정하지 않는다
                    res.update(answer='UNKNOWN', path='vlm_colordiff', reason=f'VLM same이지만 옷 색 차이 d={d:.1f}가 큼')
                elif v['match'] == 'same' and not p['vlm_same']:
                    res.update(answer='UNKNOWN', path='vlm_same', reason='VLM same은 같은 사람 근거로 약해 OWNER로 확정하지 않음')
                elif v['match'] is not None:
                    res.update(answer={'different': 'THEFT', 'same': 'OWNER', 'unsure': 'UNKNOWN'}[v['match']],
                               path='vlm')
                else:
                    # 실패 처리: 경량 결과를 쓰되, 상위 판정까지 간 경우는 OWNER로 내지 않는다
                    res.update(answer='THEFT' if light == 'THEFT' else 'UNKNOWN', path='vlm_fail',
                               reason=f"상위 판정 실패({v['error']}) -> 경량 결과 {light}")
    res.update(note=note, mode=mode, vlm_calls=vlm_calls, owner_vlm_sec=owner_vlm_sec,
               taker_pre_calls=tpre_calls, taker_pre_used=tpre_used, taker_pre_sec=round(tpre_sec, 2))
    res.update(t_confirm=next((e['t'] for e in reversed(events) if e['event'] in ('taken', 'taken_at_end')), None)
               if state == 'TAKEN' else None)
    res.update(yolo_calls=tracker.calls, yolo_sec=round(tracker.sec, 2), s0_sec=round(s0_sec, 2),
               total_sec=round(time.perf_counter() - t_wall0, 2), params=p)

    (out_dir / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    with open(out_dir / 'timeline.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return res


def main():
    ap = argparse.ArgumentParser(description='오프라인 도난 감지 1차 버전 (S0-S2 + S3 경량 판정)')
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--model', default=DEFAULT_MODEL, help=f'YOLO 가중치 (기본: {DEFAULT_MODEL})')
    ap.add_argument('--out', default='results')
    ap.add_argument('--video', action='store_true', help='확인용 주석 영상(debug.mp4) 저장')
    ap.add_argument('--set', nargs='*', default=[], help='파라미터 바꾸기, 예: --set debounce=2 t_low=10')
    ap.add_argument('--mode', choices=['B1', 'P', 'B3'], default='P',
                    help='B1: 경량 판정만 / P: 애매할 때만 VLM (기본) / B3: 반출마다 VLM')
    ap.add_argument('--vlm-url', default='http://127.0.0.1:8080', help='llama-server 주소')
    a = ap.parse_args()
    if a.mode != 'B1':
        from vlm_judge import server_ok
        if not server_ok(a.vlm_url):
            print(f'[경고] {a.vlm_url} 에 llama-server가 없습니다. 상위 판정은 모두 실패(vlm_fail)로 처리됩니다.')
    p = dict(P)
    for kv in a.set:
        k, v = kv.split('=', 1)
        if k not in p:
            raise SystemExit(f'[오류] 모르는 파라미터: {k}')
        p[k] = type(p[k])(v)
    P['crop_shape'] = p['crop_shape']          # nearest_crops는 여러 곳에서 불려 전역값을 본다 (--set crop_shape=0 반영)
    out_root = Path(a.out)
    summary = []
    for c in a.clips:
        tr = PersonTracker(a.model, p['conf'])      # 클립마다 새로 (추적 ID 초기화)
        r = process(c, tr, out_root / Path(c).stem, p, a.video, a.mode, a.vlm_url)
        summary.append(r)
        vlm = f" VLM={r['vlm_match']}({r['vlm_cue']}, {r['vlm_sec']}s{', ' + r['vlm_error'] if r['vlm_error'] else ''})" \
            if 'vlm_sec' in r else ''
        pre = f" | 미리 묘사 {r['taker_pre_calls']}회 재사용 {r['taker_pre_used']}" if p['taker_pre'] else ''
        print(f"[{r['clip']}] {r['answer']:7s} path={r['path']:10s} [{a.mode}] t_take={r['t_take']} (사라짐 {r['t_absent']}, 확정 {r['t_confirm']}) "
              f"d_up={r.get('d_up')} d_low={r.get('d_low')}{vlm} 샘플(주인/반출자)={r.get('owner_samples')}/{r.get('taker_samples')} | YOLO {r['yolo_calls']}회 {r['yolo_sec']}s | "
              f"전체 {r['total_sec']}s{pre} | 이벤트 {[(e['event'], e['t']) for e in r['events']]}")
    keys = ['clip', 'mode', 'answer', 'path', 't_take', 't_seen', 't_absent', 't_confirm', 'd_up', 'd_low', 'd',
            'owner_L', 'taker_L',
            'vlm_match', 'vlm_cue', 'vlm_sec', 'vlm_error', 'vlm_calls', 'owner_vlm_sec',
            'yolo_calls', 'yolo_sec', 's0_sec', 'total_sec', 'note', 'torso', 'taker_pre_calls', 'taker_pre_used']
    out_root.mkdir(exist_ok=True)
    with open(out_root / 'results.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader(); w.writerows(summary)
    print(f'[저장] {out_root}/results.csv 와 클립별 폴더')


if __name__ == '__main__':
    main()