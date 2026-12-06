# -*- coding: utf-8 -*-
"""
채점.py - labels.csv(정답)와 theft_detect.py의 results.csv(예측)를 맞춰 성적표를 만든다.

  python 채점.py labels.csv r_eval_B1/results.csv r_eval_P/results.csv r_eval_B3/results.csv

채점 규칙 (공지 18쪽, 03 문서)
  - OWNER 클립: 답이 OWNER면 정답 (t_take 무관)
  - THEFT 클립: 답이 THEFT이고 |예측 t_take - 정답 t_take| <= 1.0초일 때만 정답 (엄격 정답)
  - 도난 놓침 = 정답 THEFT를 OWNER로 냄(가장 큰 감점), 오경보 = 정답 OWNER를 THEFT로 냄, UNKNOWN은 따로 셈
  - 클립이 결과에 없으면 '누락'으로 오답 처리하고 분모에서 빼지 않는다
"""
import csv, statistics, sys
from collections import defaultdict
from pathlib import Path

TOL = 1.0


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load_labels(p):
    with open(p, encoding='utf-8-sig') as f:
        return {r['clip_id'].strip(): r for r in csv.DictReader(f)}


def load_results(p):
    out = {}
    with open(p, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            cid = Path(r['clip']).stem.split('_')[0]          # c001_T1_on.mp4 -> c001
            out[cid] = r
    return out


def score(labels, res):
    rows = []
    for cid, lab in sorted(labels.items()):
        truth, typ = lab['answer'].strip(), lab['type'].strip()
        r = res.get(cid)
        pred = r['answer'] if r else 'MISSING'
        tp, tt = (fnum(r.get('t_take')) if r else None), fnum(lab['t_take'])
        err = abs(tp - tt) if (tp is not None and tt is not None) else None
        if truth == 'OWNER':
            ok = pred == 'OWNER'
        else:
            ok = pred == 'THEFT' and err is not None and err <= TOL
        rows.append(dict(cid=cid, typ=typ, truth=truth, pred=pred, ok=ok, err=err,
                         path=r.get('path', '') if r else '', vlm=r.get('vlm_match', '') if r else '',
                         calls=int(fnum(r.get('vlm_calls')) or 0) if r else 0,
                         vlm_sec=fnum(r.get('vlm_sec')) if r else None,
                         total=fnum(r.get('total_sec')) if r else None))
    return rows


def summary(name, rows):
    n = len(rows)
    th = [x for x in rows if x['truth'] == 'THEFT']; ow = [x for x in rows if x['truth'] == 'OWNER']
    strict = sum(x['ok'] for x in rows)
    theft_label = sum(x['pred'] == 'THEFT' for x in th)
    theft_strict = sum(x['ok'] for x in th)
    miss = sum(x['pred'] == 'OWNER' for x in th)
    fa = sum(x['pred'] == 'THEFT' for x in ow)
    unk = sum(x['pred'] == 'UNKNOWN' for x in rows)
    errs = [x['err'] for x in th if x['pred'] == 'THEFT' and x['err'] is not None]
    calls = sum(x['calls'] for x in rows)
    vsec = [x['vlm_sec'] for x in rows if x['vlm_sec']]
    tot = [x['total'] for x in rows if x['total']]
    return dict(name=name, n=n, strict=strict, theft_label=theft_label, theft_strict=theft_strict, n_theft=len(th),
                miss=miss, fa=fa, n_owner=len(ow), unk=unk,
                err_med=statistics.median(errs) if errs else None, err_max=max(errs) if errs else None,
                calls=calls, vlm_med=statistics.median(vsec) if vsec else None,
                total_sum=sum(tot) if tot else None)


def main():
    labels = load_labels(sys.argv[1])
    runs = [(Path(p).parent.name, score(labels, load_results(p))) for p in sys.argv[2:]]
    print('## 요약\n')
    print('| 구성 | 엄격 정답 | 도난 맞힘(라벨) | 도난 맞힘(±1초) | 도난→OWNER | 오경보(OWNER→THEFT) | UNKNOWN | 시각 오차 중앙/최대 | VLM 호출 | VLM 1회 중앙 | 전체 처리 합 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for name, rows in runs:
        s = summary(name, rows)
        f = lambda v, d=2: '-' if v is None else f'{v:.{d}f}'
        print(f"| {name} | {s['strict']}/{s['n']} | {s['theft_label']}/{s['n_theft']} | {s['theft_strict']}/{s['n_theft']} | "
              f"{s['miss']} | {s['fa']}/{s['n_owner']} | {s['unk']} | {f(s['err_med'])} / {f(s['err_max'])}초 | "
              f"{s['calls']} | {f(s['vlm_med'])}초 | {f(s['total_sum'], 0)}초 |")
    print('\n## 클립별 (O = 엄격 정답)\n')
    head = '| clip | 유형 | 정답 | ' + ' | '.join(name for name, _ in runs) + ' |'
    print(head); print('|' + '---|' * (3 + len(runs)))
    by = [dict((x['cid'], x) for x in rows) for _, rows in runs]
    for cid in sorted(labels):
        cells = []
        for d in by:
            x = d[cid]
            e = '' if x['err'] is None or x['truth'] != 'THEFT' else f" {x['err']:.1f}s"
            v = f" vlm:{x['vlm']}" if x['vlm'] else ''
            cells.append(f"{'O' if x['ok'] else 'X'} {x['pred']}({x['path']}{v}){e}")
        lab = labels[cid]
        print(f"| {cid} | {lab['type']} | {lab['answer']} {lab['t_take']} | " + ' | '.join(cells) + ' |')
    print('\n## 유형별 엄격 정답\n')
    print('| 유형 | ' + ' | '.join(name for name, _ in runs) + ' |'); print('|' + '---|' * (1 + len(runs)))
    types = sorted({labels[c]['type'] for c in labels}, key=lambda t: (t[0] != 'T', t))
    for t in types:
        cells = []
        for _, rows in runs:
            sub = [x for x in rows if x['typ'] == t]
            cells.append(f"{sum(x['ok'] for x in sub)}/{len(sub)}")
        print(f'| {t} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
