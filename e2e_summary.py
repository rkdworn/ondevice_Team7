# -*- coding: utf-8 -*-
"""
e2e_summary.py - live_demo.py 결과(result.json)로 실시간 E2E 표를 만든다 (보드 · 노트북 어디서나).

  python3 e2e_summary.py labels.csv live_runs/tp0 live_runs/tp1 [...]

  E2E = t_verdict(화면에 판정이 뜬 영상 시각) - 정답 t_take. 정답에 t_take가 있는 클립만 센다 (14주차: 사라진 순간 -> 판정)
  경로: VLM = 상위 판정을 물은 클립, FAST = 옷 색으로 바로 결론(샘플 부족 보류 포함)
  확정→판정 = t_verdict - t_confirm (반출 확정 뒤 판정이 뜨기까지 기다린 시간)
  P95는 선형 보간 (numpy.percentile 기본과 같음)
"""
import csv, json, math, statistics, sys
from pathlib import Path


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    f = math.floor(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def load_labels(p):
    with open(p, encoding='utf-8-sig') as f:
        return {r['clip_id'].strip(): r for r in csv.DictReader(f)}


def load_runs(d, labels):
    out = {}
    for rj in sorted(Path(d).glob('*/result.json')):
        r = json.loads(rj.read_text(encoding='utf-8'))
        cid = rj.parent.name.split('_')[0]
        lab = labels.get(cid)
        tt = fnum(lab['t_take']) if lab else None
        if tt is None:
            continue
        asked = r.get('vlm_asked')
        if asked is None:                                  # 12-06 전 결과에는 vlm_asked가 없다 -> 판정 설명으로 판단
            asked = str(r.get('detail') or '').startswith('VLM')
        tv, tc = r.get('t_verdict'), r.get('t_confirm')
        out[cid] = dict(truth=lab['answer'], verdict=r.get('verdict'), path=r.get('path') or '', asked=bool(asked),
                        t_take=r.get('t_take'), t_label=tt, t_clear=r.get('t_clear'), t_absent=r.get('t_absent'),
                        t_confirm=tc, t_verdict=tv, e2e=(tv - tt) if tv is not None else None,
                        wait=(tv - tc) if (tv is not None and tc is not None) else None,
                        pre_calls=r.get('taker_pre_calls'), pre_used=r.get('taker_pre_used'),
                        fps=r.get('fps_median'), fps_min=r.get('fps_min'))
    return out


def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    return f"{statistics.median(xs):.2f} / {max(xs):.2f} / {pct(xs, 95):.2f} (n={len(xs)})"


def main():
    labels = load_labels(sys.argv[1])
    runs = [(Path(d).name, load_runs(d, labels)) for d in sys.argv[2:]]
    f = lambda v: '-' if v is None else f'{v:.2f}'
    print('## E2E 요약 (중앙 / 최대 / P95, 초)\n')
    print('| 구성 | 전체 | VLM 경로 | FAST 경로 | VLM 확정→판정 | 판정 없음 | 미리 묘사 호출 · 재사용 | 처리 fps 최저 |')
    print('|---|---|---|---|---|---|---|---|')
    for name, rs in runs:
        v = [x for x in rs.values() if x['asked']]; fa = [x for x in rs.values() if not x['asked']]
        none = [c for c, x in rs.items() if x['t_verdict'] is None]
        calls = sum(int(x['pre_calls'] or 0) for x in rs.values())
        used = sum(1 for x in rs.values() if x['pre_used'])
        fmin = min((x['fps_min'] for x in rs.values() if x['fps_min'] is not None), default=None)
        print(f"| {name} | {stat([x['e2e'] for x in rs.values()])} | {stat([x['e2e'] for x in v])} | "
              f"{stat([x['e2e'] for x in fa])} | {stat([x['wait'] for x in v])} | {','.join(none) or '0'} | "
              f"{calls} · {used}/{len(v)} | {f(fmin)} |")
    print('\n## 클립별 E2E (판정 경로, 확정→판정)\n')
    print('| clip | 정답 t_take | ' + ' | '.join(n for n, _ in runs) + ' |')
    print('|' + '---|' * (2 + len(runs)))
    for cid in sorted({c for _, rs in runs for c in rs}):
        cells = []
        for _, rs in runs:
            x = rs.get(cid)
            if x is None:
                cells.append('없음'); continue
            pre = ' 재사용' if x['pre_used'] else ''
            cells.append(f"{f(x['e2e'])} ({x['verdict']} {x['path']}{pre}, {f(x['wait'])})")
        lab = next(rs[cid] for _, rs in runs if cid in rs)
        print(f"| {cid} | {lab['truth']} {lab['t_label']} | " + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
