# 오프라인 도난 감지 시스템 (온디바이스 AI 기말 프로젝트 7조)

책상에 둔 물건이 사라졌을 때, 가져간 사람이 **주인인지 다른 사람(도난)인지를 옷차림으로만** 판단하는 온디바이스 AI 시스템입니다.  
**Jetson Orin Nano Super 8GB**와 **USB 웹캠(Logitech C270)**만으로 완전 오프라인 환경에서 동작하며, **얼굴 인식과 물건 종류·위치 하드코딩을 사용하지 않습니다.**

- **입력:** 고정 카메라 녹화 영상(1280×720, 30fps, 40초 이하, 시작 3~5초 빈 화면) 또는 실시간 웹캠 스트림
- **출력:** 클립마다 `THEFT / OWNER / UNKNOWN`, **반출 시각 `t_take`(초)**, 판정 경로(`path`) 및 근거 로그
- **설계 원칙:** 싼 단계가 먼저 거르고 애매할 때만 무거운 단계를 부르는 **캐스케이드(Cascade)** + 도난을 `OWNER`로 놓치는 최대 감점을 피하는 **보수적 보류(`UNKNOWN`)**

---

## 1. E2E 파이프라인

```text
S0 변화 감지 (매 프레임, 320px 배경 차분)
  │ 물건 자리 밖 변화 ≥ 0.4% (gate 열림)
  ▼
S1 사람 검출·추적 (3프레임마다 YOLO26n TensorRT FP16 + IoU 추적)
  ▼
S2 상태기계 (EMPTY → PLACED → OWNER_AWAY → TAKEN, 반출 시각 t_take / t_absent / t_confirm 산출)
  │ 반출 없이 종료 또는 제자리 복귀(N2) ──► OWNER (no_take)
  ▼ 반출 확정(TAKEN) 시
S3 경량 판정 (상의·하의 Lab 색 중앙값 거리 d)
  ├─ d ≥ 25 (색이 확연히 다름) ─────────► THEFT (FAST)
  └─ d < 25 (색이 비슷하거나 애매) ──────► S3 상위 판정 (Qwen3-VL-2B-Instruct 속성 추출 → 규칙 비교)
                                              ├─ CORE 속성 불일치 ──► THEFT (VLM)
                                              └─ SOFT 불일치 / 같음 / 실패 ──► UNKNOWN (부분 점수 방어)
```

- **얼굴 인식 금지 준수:** 옷차림(색·무늬·종류·소매·백팩·모자)만 사용하며, 머리가 화면에 보이는 구도에서는 VLM 입력 시 얼굴 대역(박스 상단 6~18%, 가로 25~75%)을 자동 마스킹합니다.
- **시각 출력:** 물건이 마지막으로 보인 시각(`t_seen`), 빈 책상이 처음 보인 시각(`t_absent`), 반출 확정 시각(`t_confirm`), 최종 추정 반출 시각(`t_take`)을 모두 기록합니다.

---

## 2. 실행 환경 및 모델 버전

| 항목 | 버전 · 구성 |
|---|---|
| 보드 | Jetson Orin Nano Super 8GB, L4T R36.5.2 (JetPack 6 계열), CUDA 12.6, TensorRT 10.3 |
| 사람 검출 (S1) | **YOLO26n** (Ultralytics 8.4.142), TensorRT 10.3 FP16 엔진 `models/yolo26n.engine` (`imgsz=640`, `conf=0.30`, 사람 클래스만) |
| 상위 판정 (S3) | **Qwen3-VL-2B-Instruct** GGUF `Q4_K_M` + `mmproj Q8_0` (`Qwen/Qwen3-VL-2B-Instruct-GGUF`), `llama.cpp` `llama-server` (`-ngl 99 -c 2048 -np 1`) |
| Python | Python 3.10, PyTorch 2.8.0 (CUDA), torchvision 0.23.0, ultralytics 8.4.142, numpy 1.26.1, OpenCV 4.8 |
| 카메라 | Logitech C270, MJPEG 1280×720 30fps, 자동 화이트밸런스·노출 비활성화 |

> **모델 가중치 안내:** `.pt`, `.engine`, `.gguf` 파일은 GitHub 용량 제한(100MB)과 TensorRT 보드 종속성 때문에 저장소에 포함하지 않았습니다.
> - VLM 모델: `~/llm/models/qwen3vl2b/`에 `Qwen3VL-2B-Instruct-Q4_K_M.gguf`, `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` 배치
> - YOLO 엔진: VLM 서버를 끈 상태에서 `YOLO('models/yolo26n.pt').export(format='engine', half=True, imgsz=640)`로 보드에서 빌드 (`models/yolo26n.engine`이 없으면 `.pt` 자동 사용)

---

## 3. 설치 및 실행 방법 (Jetson 호스트 기준)

### 3.1 VLM 서버 실행 (`P` · `B3` 모드에 필요)

```bash
source ~/theft_py/env.sh            # torch · ultralytics 환경 로드 (환경에 맞게 조정)
source vlm_server.sh                # start_vlm / stop_vlm 함수 로드 (저장소 루트에서 실행)
start_vlm q3vl                      # Qwen3-VL-2B 서버를 127.0.0.1:8080에 기동 (약 10~20초)

# ... 판정 또는 라이브 시연 실행 ...

stop_vlm                            # 서버 종료 (메모리 약 2.5GB 반환)
```

> `llama-server` 경로가 다른 환경에서는 아래처럼 직접 띄울 수 있습니다(`--vlm-url`로 주소 변경 가능):
> ```bash
> llama-server \
>   -m <경로>/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
>   --mmproj <경로>/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
>   -ngl 99 -c 2048 -np 1 --host 127.0.0.1 --port 8080
> ```

### 3.2 오프라인 영상 일괄 판정 및 채점

```bash
# 기본 실행 (mode P: 애매할 때만 VLM 호출)
python3 theft_detect.py clips/*.mp4 --out results

# 비교군 실행 (B1: 경량만 / B3: 반출마다 VLM)
python3 theft_detect.py clips/*.mp4 --mode B1 --out r_b1
python3 theft_detect.py clips/*.mp4 --mode B3 --out r_b3

# 단일 클립 + 디버그 주석 영상(debug.mp4) 저장
python3 theft_detect.py clips/c004_T4_on.mp4 --video --out r_debug

# 파라미터 변경 (Ablation: t_low, debounce 등)
python3 theft_detect.py clips/*.mp4 --set t_low=4 debounce=2 --out r_ablation

# 정답 CSV(dataset/labels.csv)와 대조 채점
python3 채점.py dataset/labels.csv r_b1/results.csv results/results.csv r_b3/results.csv
```

#### 출력 파일
- `results/results.csv`: 클립별 요약 (`clip`, `mode`, `answer`, `path`, `t_take`, `t_seen`, `t_absent`, `t_confirm`, `d_up`, `d_low`, `d`, `vlm_match`, `vlm_cue`, `vlm_sec`, `vlm_calls`, `taker_pre_calls`, `taker_pre_used`, `yolo_calls`, `total_sec`, `note`)
- `results/<클립명>/`: `result.json`(이벤트·속성·파라미터), `timeline.csv`(프레임별 상태), `event_*.jpg`, `owner_*.jpg`, `taker_*.jpg`

### 3.3 실시간 라이브 데모

```bash
# 1) 보드 터미널에서 직접 실행 (화면 스트림 끄고 live.mp4 + result.json 저장, 처음 3초는 빈 화면)
python3 live_demo.py --mode P --no-stream --out live_runs/cam_demo

# 2) 보드에서 녹화 클립을 실제 속도로 재생하며 측정 (--no-stream 생략 시 stdout으로 JPEG 스트림 출력)
python3 live_demo.py --mode P --file clips/c004_T4_on.mp4 --no-stream --out live_runs/tp2/c004_T4_on

# 3) 노트북(Windows PowerShell)에서 보드 화면을 SSH로 받아 실시간 창으로 보기
#    (전제: ~/.ssh/config 에 호스트명 'odai' 등록, 보드 경로 ~/theft 에 코드 배치)
python 시연_보기.py                                  # 웹캠 실시간 시연 (mode P)
python 시연_보기.py --file clips/c004_T4_on.mp4      # 녹화 클립 실시간 재생 시연
```

- 화면 상단에 시각·FSM 상태·처리 FPS·YOLO 호출 수, 하단에 최종 판정(`THEFT`/`OWNER`/`UNKNOWN`)과 경로(`FAST`/`VLM`/`HOLD`)가 실시간 표시됩니다.
- VLM 요청은 별도 스레드에서 비동기로 처리해 화면 멈춤을 막습니다.
- 실시간 E2E 지연 집계 (`<실험폴더>/<클립폴더>/result.json` 구조의 상위 폴더 전달):
  ```bash
  python3 e2e_summary.py dataset/labels.csv live_runs/tp2
  ```

---

## 4. 주요 실험 결과 (우리 팀 개발·제출 20편 기준)

> **참고:** 아래 20편은 규칙과 기준값 선택에 사용된 개발 겸 자체 평가 세트입니다.

| 구성 | 엄격 정답 | 도난→OWNER | 오경보 | UNKNOWN | VLM 호출 (총 / 반출자) | 전체 처리 합 |
|---|---:|---:|---:|---:|---:|---:|
| `B1` (경량 판정만) | 10 / 20 | 0 | 0 | 10 | 0 / 0 | 173초 |
| **`P` (애매할 때만 VLM, 기본)** | **13 / 20** | **0** | **0** | **7** | **30 / 10** | **239초** |
| `B3` (반출마다 VLM) | 13 / 20 | 0 | 0 | 7 | 33 / 13 | 245초 |
| `P` (`vlm_pre=0`, 미리 묘사 끔) | 13 / 20 | 0 | 0 | 7 | 20 / 10 | 218초 |

- **반출 시각(`t_take`):** 반출 12건 모두 ±1초 이내 (THEFT 정답 6편 기준 오차 중앙 `0.12초`, 최대 `0.87초`)
- **실시간 판정 지연(E2E, `live_demo.py`, `taker_pre=2`, n=12):** 실제 반출 → 화면 판정 중앙 **`3.08초`**, P95 **`4.55초`** (< 5초), 최대 **`4.70초`**
- **자원 사용:** 최대 RAM **`5,374MB`** (< 7GB, 보드 전체 7,607MB), 실시간 처리 중앙 **`29.95~30fps`** (VLM 실행 중 최저 13.7fps)

---

## 5. 주요 파라미터 (`theft_detect.py`의 `P`)

| 이름 | 기본값 | 설명 |
|---|---|---|
| `diff_thr` · `gate_min` | `25` · `0.004` | 배경과 밝기 차이 > 25인 화소가 물건 자리 밖에 0.4% 이상일 때 S1 게이트 열림 |
| `stride` · `conf` | `3` · `0.30` | YOLO26n을 3프레임마다 실행, 사람 신뢰도 0.30 |
| `place_sec` · `away_sec` · `debounce` | `1.5` · `2.0` · `1.0초` | 놓임 확정 · 주인 이탈 · 반출 확정 시간 |
| `take_rule` · `take_max` | `1` · `1.5초` | `t_take = min((t_seen + t_absent) / 2, t_seen + 1.5)` |
| `t_high` · `t_low` | `25.0` · `0.0` | `d ≥ 25` → 즉시 `THEFT`, 색 유사만으로 `OWNER` 확정 금지 |
| `vlm_prompt` · `vlm_bag_core` | `3` · `1` | JSON Schema 속성 7개 추출(`plain` 명시), `CORE`(상의 색·무늬·하의 색·백팩) 불일치 시 `THEFT` |
| `vlm_same` | `0` | 반출 후 VLM이 "같음"으로 답해도 `OWNER` 대신 `UNKNOWN` 보류(도난→OWNER 감점 방어) |
| `vlm_pre` · `taker_pre` | `1` · `2` | 주인 이탈 시 주인 미리 묘사 + 빈 책상 최초 관측 시 반출자 미리 묘사로 E2E 지연 단축 |
| `vlm_timeout` | `4.0초` | VLM 묘사 1회 제한 시간 (실패 시 `THEFT`가 아니면 `UNKNOWN` 폴백) |
| `return_sec` · `return_unclear` | `1.0초` · `0` | 반출 뒤 놓일 때 모습(`present`)이 1초 다시 보이면 반출 취소(N2) |
| `see_through` · `place_cancel` · `bg_person_free` | `1` · `1` · `1` | 사람 뒤 물건 투과 관측, 이탈 전 놓임 취소, 배경 구간 사람 프레임 제외 |

모든 규칙은 `--set 이름=0`으로 비활성화해 이전 동작과 비교할 수 있습니다.

---

## 6. 저장소 파일 구성

| 파일 / 폴더 | 설명 |
|---|---|
| `theft_detect.py` | 오프라인 도난 감지 파이프라인 본체 (`S0~S3`, `B1`/`P`/`B3`, ablation) |
| `vlm_judge.py` | VLM 속성 추출(`llama-server`, JSON Schema) · 규칙 비교 · 실패 처리 |
| `live_demo.py` | Jetson 실시간 도난 감지 시연 프로그램 (카메라 / 클립 실시간 재생) |
| `시연_보기.py` | 노트북에서 SSH로 `live_demo.py` 스트림을 수신해 띄우는 뷰어 |
| `vlm_server.sh` | `llama-server` 기동·종료 스크립트 (`start_vlm q3vl` / `stop_vlm`) |
| `채점.py` | `dataset/labels.csv`와 `results.csv` 대조 채점 도구 |
| `e2e_summary.py` | `live_demo.py` 실행 결과(`result.json`) 기반 E2E 지연(중앙·최대·P95) 집계 |
| `peek.py` | 특정 구간의 프레임 격자 이미지를 뽑는 `t_take` 라벨 검수 도구 |
| `dataset/labels.csv` | 제출 20편(`c001`~`c020`) 정답 라벨 (`clip_id,type,answer,t_take,diff`) |

> **데이터셋 MP4 안내:** 출연자 초상권 보호 및 파일 용량(약 400MB) 문제로 `*.mp4` 영상은 본 저장소에 포함하지 않았으며 별도 경로(강의 제출란)로 제출합니다.

---

## 7. AI 도구 사용 내역

- **코드 작성·실험 설계·분석:** Claude Code (Anthropic, Claude Opus 5.5)
- **독립 검토:** Claude Fable 5.2(최종 구성 검토), Gemini(Gemini 4 Neon) · ChatGPT(GPT-6.2 Astra)(설계 검토·첫 성적 교차검증)
- 모든 판정 규칙과 파라미터는 우리 팀 개발 클립의 실측 결과로 결정했으며, 근거를 코드 주석과 보고서에 기록했습니다.
