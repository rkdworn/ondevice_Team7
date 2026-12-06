# VLM 서버 켜고 끄기 (다른 시험 스크립트가 source 한다). 사용: source vlm_server.sh; start_vlm smol; ...; stop_vlm
#   이름: q3vl(Qwen3-VL-2B, 12-04 최종 기본), smol(SmolVLM2-2.2B), q25(Qwen2.5-VL-3B), q35(Qwen3.5-2B, JSON 실패로 미사용)
#   이름을 안 주면 q3vl
start_vlm () {
  set -- "${1:-q3vl}"
  local M=~/llm/models ARGS=""
  case "$1" in
    smol) ARGS="-m $M/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf --mmproj $M/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf" ;;
    q25)  ARGS="-m $M/qwen25vl3b/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj $M/qwen25vl3b/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" ;;
    q3vl) ARGS="-m $M/qwen3vl2b/Qwen3VL-2B-Instruct-Q4_K_M.gguf --mmproj $M/qwen3vl2b/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" ;;
    q35)  ARGS="-m $M/qwen35_2b/Qwen3.5-2B-Q4_K_M.gguf --mmproj $M/qwen35_2b/mmproj-F16.gguf"
          ~/llm/bin/llama-server --help 2>/dev/null | grep -q -- "--reasoning-budget" && ARGS="$ARGS --reasoning-budget 0" ;;
    *) echo "[start_vlm] 모르는 이름: $1"; return 1 ;;
  esac
  pkill -f 'llm/bin/llama-server' 2>/dev/null; sleep 2
  LD_LIBRARY_PATH=~/llm/bin nohup ~/llm/bin/llama-server $ARGS -ngl 99 -c 2048 -np 1 --host 127.0.0.1 --port 8080 \
    > ~/llm/server_$1.log 2>&1 &
  python3 -c "
import sys; sys.path.insert(0, '.'); import time, vlm_judge as v
for i in range(150):
    if v.server_ok(): break
    time.sleep(1)
print('[start_vlm] $1', '준비' if v.server_ok() else '실패', i, 's')
sys.exit(0 if v.server_ok() else 1)"
}
stop_vlm () { pkill -f 'llm/bin/llama-server' 2>/dev/null; sleep 2; }
