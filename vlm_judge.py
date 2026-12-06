# -*- coding: utf-8 -*-
"""
vlm_judge.py - S3 상위 판정: 주인 · 반출자 옷차림을 VLM(SmolVLM2-2.2B, llama-server)으로 비교한다.

  방식 (12-01 질문 방식 시험으로 결정):
    두 사람을 직접 비교하게 하면 거의 항상 same이라고 답했다 (도난 7쌍 중 0~1쌍만 different).
    그래서 사람마다 따로 "무엇을 입었나"를 정해진 보기(JSON Schema)에서 고르게 하고, 같은지는 코드가 비교한다
    (도난 7/7, 같은 사람 5/7. 틀린 2건은 백팩만 바뀐 경우).
  비교 규칙:
    CORE(상의 색 · 상의 무늬 · 하의 색) 중 하나라도 다르면 different
    SOFT(상의 종류 · 소매 · 백팩 · 모자)만 다르면 unsure  (같은 사람의 크롭끼리도 자주 바뀌는 속성)
    모두 같으면 same
  12-04 v4 (prompt_v=2, Gemini · GPT 교차검증 반영):
    옛 프롬프트는 무늬를 'stripes, logo or text'로만 설명해 검은 무지 옷도 stripes로 답했다 -> plain을 명시.
    모든 속성에 'unknown'(너무 어둡거나 흐리거나 가려져 안 보임)을 허용하고, unknown은 같음 · 다름 어느 쪽으로도 세지 않는다.
    same은 모든 속성이 보이고(unknown 아님) 같을 때만 (하나라도 안 보이면 unsure). prompt_v=1이면 옛 방식과 같다.
  실패 처리: 한 번 묻는 데 timeout(기본 3초). 시간 초과는 재시도하지 않고, 연결 오류 · 형식 오류는 1회 재시도.
    실패하면 match=None (판정 코드가 경량 결과로 대체하되 OWNER로는 내지 않는다).
  서버는 따로 띄워 둔다:
    LD_LIBRARY_PATH=~/llm/bin ~/llm/bin/llama-server -m <SmolVLM2 gguf> --mmproj <mmproj gguf> \
        -ngl 99 -c 2048 -np 1 --host 127.0.0.1 --port 8080
"""
import base64, json, socket, time, urllib.error, urllib.request

import cv2
import numpy as np

DEFAULT_URL = 'http://127.0.0.1:8080'
COLORS = ['black', 'white', 'gray', 'red', 'blue', 'green', 'yellow', 'brown', 'beige', 'other']
ATTR_SCHEMA = {
    'type': 'object',
    'properties': {
        'top_color': {'type': 'string', 'enum': COLORS},
        'top_type': {'type': 'string', 'enum': ['t-shirt', 'shirt', 'sweater', 'hoodie', 'jacket', 'coat', 'other']},
        'top_pattern': {'type': 'string', 'enum': ['plain', 'stripes', 'logo_or_text', 'checked', 'other']},
        'sleeve': {'type': 'string', 'enum': ['short', 'long']},
        'bottom_color': {'type': 'string', 'enum': COLORS},
        'backpack': {'type': 'string', 'enum': ['yes', 'no']},
        'hat': {'type': 'string', 'enum': ['yes', 'no']},
    },
    'required': ['top_color', 'top_type', 'top_pattern', 'sleeve', 'bottom_color', 'backpack', 'hat'],
}
CORE = ['top_color', 'top_pattern', 'bottom_color']
SOFT = ['top_type', 'sleeve', 'backpack', 'hat']
DESCRIBE_PROMPT = ('The photo shows one person; the face may be cut off. Describe only what the person wears: '
                   'top color, top type, top pattern (stripes, logo or text), sleeve length, bottom color, and '
                   'whether the person wears a backpack or a hat. Ignore the background and objects on the desk. '
                   'Answer with JSON only.')
# 짧은 키 (생성 토큰을 줄이려고). 모델이 쓰는 키 -> 코드 안에서 쓰는 이름
SHORT = {'top': 'top_color', 'type': 'top_type', 'pattern': 'top_pattern', 'sleeve': 'sleeve',
         'bottom': 'bottom_color', 'backpack': 'backpack', 'hat': 'hat'}
ATTR_SCHEMA_SHORT = {
    'type': 'object',
    'properties': {k: ATTR_SCHEMA['properties'][v] for k, v in SHORT.items()},
    'required': list(SHORT),
}
DESCRIBE_PROMPT_SHORT = ('The photo shows one person; the face may be cut off. Describe only what the person wears. '
                         'top = top color, type = top type, pattern = top pattern (stripes, logo or text), '
                         'sleeve = sleeve length, bottom = bottom color, backpack and hat = worn or not. '
                         'Ignore the background and objects on the desk. Answer with JSON only.')


def _with_unknown(schema):
    """모든 보기에 'unknown'을 더한 사본 (prompt_v=2)."""
    s = json.loads(json.dumps(schema))
    for v in s['properties'].values():
        if 'unknown' not in v['enum']:
            v['enum'] = v['enum'] + ['unknown']
    return s


ATTR_SCHEMA_V2 = _with_unknown(ATTR_SCHEMA)
ATTR_SCHEMA_SHORT_V2 = _with_unknown(ATTR_SCHEMA_SHORT)
_V2_TAIL = ('Use "unknown" for anything too dark, blurred or hidden to tell; do not guess. '
            'Ignore the background and objects on the desk. Answer with JSON only.')
DESCRIBE_PROMPT_V2 = ('The photo shows one person; the face may be cut off. Describe only clothing that is clearly visible: '
                      'top color, top type, top pattern (plain if there is no visible print, otherwise stripes, '
                      'logo_or_text, checked or other), sleeve length, bottom color, and whether the person wears '
                      'a backpack or a hat. ' + _V2_TAIL)
DESCRIBE_PROMPT_SHORT_V2 = ('The photo shows one person; the face may be cut off. Describe only clothing that is clearly visible. '
                            'top = top color, type = top type, pattern = top pattern (plain if there is no visible print, '
                            'otherwise stripes, logo_or_text, checked or other), sleeve = sleeve length, '
                            'bottom = bottom color, backpack and hat = worn or not. ' + _V2_TAIL)
# v3: plain만 명시하고 unknown은 없음 (12-04 v4 시험에서 v2는 SmolVLM2가 무늬 · 하의 · 가방 · 모자를 거의 다 unknown으로 답해
#     밝은 장소 1에서도 색 말고는 판정하지 못했다 -> 무늬 설명의 편향만 고친 판을 따로 시험)
_PATTERN_PLAIN = 'top pattern (plain if there is no visible print, otherwise stripes, logo_or_text, checked or other)'
DESCRIBE_PROMPT_V3 = ('The photo shows one person; the face may be cut off. Describe only what the person wears: '
                      'top color, top type, ' + _PATTERN_PLAIN + ', sleeve length, bottom color, and '
                      'whether the person wears a backpack or a hat. Ignore the background and objects on the desk. '
                      'Answer with JSON only.')
DESCRIBE_PROMPT_SHORT_V3 = ('The photo shows one person; the face may be cut off. Describe only what the person wears. '
                            'top = top color, type = top type, pattern = ' + _PATTERN_PLAIN + ', '
                            'sleeve = sleeve length, bottom = bottom color, backpack and hat = worn or not. '
                            'Ignore the background and objects on the desk. Answer with JSON only.')
PROMPTS = {(1, False): (DESCRIBE_PROMPT, ATTR_SCHEMA), (1, True): (DESCRIBE_PROMPT_SHORT, ATTR_SCHEMA_SHORT),
           (2, False): (DESCRIBE_PROMPT_V2, ATTR_SCHEMA_V2), (2, True): (DESCRIBE_PROMPT_SHORT_V2, ATTR_SCHEMA_SHORT_V2),
           (3, False): (DESCRIBE_PROMPT_V3, ATTR_SCHEMA), (3, True): (DESCRIBE_PROMPT_SHORT_V3, ATTR_SCHEMA_SHORT)}


def mask_face(img):
    """얼굴 대역만 회색으로 가린다 (박스 상단 6~18%, 가로 가운데 25~75%). 모자가 있을 정수리는 남긴다."""
    out = img.copy()
    h, w = out.shape[:2]
    out[int(h * 0.06):int(h * 0.18), int(w * 0.25):int(w * 0.75)] = 128
    return out


def enhance(img):
    """VLM 입력 전용 밝기 보정 (12-04 실험, 기본 꺼짐): 크롭 평균 밝기를 약 0.45로 올리는 감마 + 약한 CLAHE(L 채널).
    색 거리(ΔE) 계산에는 쓰지 않는다. 어두운 검은 옷의 큰 윤곽(가방 돌출, 후드)을 살리려는 시도."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    m = max(1.0, float(L.mean())) / 255.0
    g = float(np.clip(np.log(0.45) / np.log(m), 0.35, 1.0)) if m < 0.45 else 1.0   # 밝히기만
    L = (255.0 * (L / 255.0) ** g).astype(np.uint8)
    L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(L)
    lab[..., 0] = L
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _fit(img, W, H):
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    c = np.full((H, W, 3), 128, np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    c[y:y + r.shape[0], x:x + r.shape[1]] = r
    return c


def compose(owner, taker, W=384, H=384, sep=12, band=24, mask=True):
    """주인(LEFT) · 반출자(RIGHT) 크롭을 한 장으로 붙인다 (근거 그림 저장용, 시험 스크립트에서도 씀)."""
    if mask:
        owner, taker = mask_face(owner), mask_face(taker)
    cw = (W - sep) // 2
    c = np.zeros((H, W, 3), np.uint8)
    c[band:, :cw] = _fit(owner, cw, H - band)
    c[band:, cw + sep:cw + sep + cw] = _fit(taker, cw, H - band)
    cv2.putText(c, 'LEFT', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(c, 'RIGHT', (cw + sep + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return c


def server_ok(url=DEFAULT_URL, timeout=2.0):
    try:
        return json.load(urllib.request.urlopen(url + '/health', timeout=timeout)).get('status') == 'ok'
    except Exception:
        return False


def _post(img, url, timeout, short=True, prompt_v=1):
    """반환: (속성 dict(코드 안 이름), llama-server timings dict)"""
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    durl = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()
    prompt, schema = PROMPTS[(int(prompt_v), bool(short))]
    body = {'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': durl}},
                {'type': 'text', 'text': prompt}]}],
            'max_tokens': 90, 'temperature': 0, 'cache_prompt': False,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'attr', 'schema': schema}}}
    req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    ans = json.loads(r['choices'][0]['message']['content'])
    missing = [k for k in schema['required'] if k not in ans]
    if missing:
        raise ValueError(f'형식 오류: {missing} 없음')
    if short:
        ans = {SHORT[k]: v for k, v in ans.items() if k in SHORT}
    return ans, r.get('timings', {})


def describe(crop, url=DEFAULT_URL, timeout=3.0, retries=1, mask=True, size=(384, 384), short=True, prompt_v=1,
             enh=False):
    """사람 한 명의 옷 속성. 반환: (attrs 또는 None, error, tries, timings, 입력 그림)
    size: 모델에 넣는 그림 크기 (가로, 세로). 사람 크롭은 세로로 길어 192x384면 여백이 거의 없다.
    crop이 리스트면 장마다 묘사해 속성별 다수결(동률이면 앞 장)로 합친다 (vlm_vote, 12-04 실험)."""
    if isinstance(crop, (list, tuple)):
        outs = [describe(c, url, timeout, retries, mask, size, short, prompt_v, enh) for c in crop]
        good = [o for o in outs if o[0] is not None]
        tries = sum(o[2] for o in outs)
        if not good:
            return None, outs[0][1] if outs else 'no crop', tries, None, outs[0][4] if outs else None
        merged = {}
        for k in good[0][0]:
            vals = [o[0].get(k) for o in good]
            merged[k] = max(vals, key=lambda v: (vals.count(v), -vals.index(v)))
        pn = sum(((o[3] or {}).get('prompt_n') or 0) for o in good)
        return merged, '', tries, {'prompt_n': pn}, np.hstack([o[4] for o in outs if o[4] is not None])
    base = enhance(crop) if enh else crop
    img = _fit(mask_face(base) if mask else base, size[0], size[1])
    err, tries = '', 0
    while tries <= retries:
        tries += 1
        try:
            ans, tm = _post(img, url, timeout, short, prompt_v)
            return ans, '', tries, tm, img
        except (socket.timeout, TimeoutError):
            return None, 'timeout', tries, None, img          # 시간 초과는 재시도하지 않는다
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                return None, 'timeout', tries, None, img
            err = f'연결 오류: {e.reason}'
        except Exception as e:                                # 형식 오류 등
            err = f'{type(e).__name__}: {e}'
    return None, err, tries, None, img


def compare(a, b, bag_core=False):
    """unknown(안 보임)인 속성은 같음 · 다름 어느 쪽으로도 세지 않는다 (prompt_v=1에는 unknown이 없어 옛 결과와 같음).
    bag_core=True면 백팩을 CORE로 올린다 (12-04 실험: Qwen3-VL-2B가 가방 멘 c004 · c014만 yes, N 유형은 no)."""
    C = CORE + (['backpack'] if bag_core else [])
    S = [k for k in SOFT if k not in C]
    known = lambda k: a.get(k) not in (None, 'unknown') and b.get(k) not in (None, 'unknown')
    core = [k for k in C if known(k) and a[k] != b[k]]
    soft = [k for k in S if known(k) and a[k] != b[k]]
    if core:
        return 'different', ','.join(core)
    if soft:
        return 'unsure', ','.join(soft)
    if not all(known(k) for k in CORE + SOFT):
        # 하나라도 못 봤으면 같은 사람이라고 확정하지 않는다. 예: 머리가 잘려 모자가 unknown이면
        # '모자만 바뀐 도난(T4)'을 배제할 수 없으므로 OWNER가 아니라 UNKNOWN이 맞다.
        return 'unsure', 'unknown'
    return 'same', 'none'


def judge(owner_crop, taker_crop, url=DEFAULT_URL, timeout=3.0, retries=1, mask=True, save_path=None,
          owner_attr=None, size=(384, 384), short=True, prompt_v=1, enh=False, bag_core=False, taker_pre=None):
    """반환: dict(match=same|different|unsure|None, cue, sec, tries, error, prompt_n, owner_attr, taker_attr, taker_reused)
    owner_attr를 주면(주인이 떠날 때 미리 묘사해 둔 것) 반출자만 묻는다 -> 반출 뒤 지연이 묘사 한 번으로 준다.
    taker_pre = (속성, timings, 입력 그림): 반출자를 미리 묘사해 둔 답(taker_pre). 주면 반출자를 다시 묻지 않는다.
      부르는 쪽이 '같은 크롭 · 같은 얼굴 가림'일 때만 넘긴다 (temperature 0이라 같은 입력이면 같은 답)."""
    t0 = time.perf_counter()
    ta = 0
    pa = 0
    ia = None
    a, ea = owner_attr, ''
    if a is None:
        a, ea, ta, tma, ia = describe(owner_crop, url, timeout, retries, mask, size, short, prompt_v, enh)
        pa = tma.get('prompt_n') or 0 if tma else 0
    if a is None:
        b, eb, tb, tmb, ib = None, '주인 묘사 실패로 생략', 0, {}, None
    elif taker_pre is not None:
        b, eb, tb, tmb, ib = taker_pre[0], '', 0, taker_pre[1], taker_pre[2]
    else:
        b, eb, tb, tmb, ib = describe(taker_crop, url, timeout, retries, mask, size, short, prompt_v, enh)
    reused = a is not None and taker_pre is not None
    if save_path is not None:
        parts = [p for p in (ia, ib) if p is not None]
        if parts:
            cv2.imwrite(str(save_path), np.hstack(parts))
    sec = round(time.perf_counter() - t0, 2)
    if a is None or b is None:
        return dict(match=None, cue=None, sec=sec, tries=ta + tb, error=ea or eb, prompt_n=None,
                    owner_attr=a, taker_attr=b, taker_reused=reused)
    match, cue = compare(a, b, bag_core)
    return dict(match=match, cue=cue, sec=sec, tries=ta + tb, error='',
                prompt_n=pa + ((tmb or {}).get('prompt_n') or 0), owner_attr=a, taker_attr=b, taker_reused=reused)
