"""Read-only cross-check of the supplied records, printed statistics and actor algebra."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from export import fold, compile_head, patch, apply_patch, roundtrip
D = Path(__file__).resolve().parent
R = D / 'results'

def read_csv(name):
    with (R / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def check_data():
    summary = json.loads((R / 'summary.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((D / 'study.py').read_bytes()).hexdigest() == summary['script_sha256']
    graph = summary['graph_check']
    assert graph['families'] == sum(graph['rank_histogram']) == 2**15-1
    assert graph['comparisons'] == 15*2**14 and graph['changed_decisions'] == 0
    assert graph['max_contrast_error'] < 1e-12 and graph['distinct_graphs'] == 64

    cases = read_csv('cases.csv')
    assert len(cases) == 1728
    assert len(summary['tests']) == 12
    for stat in summary['tests']:
        part = [r for r in cases if all(str(stat[k]) == r[k] for k in ['design','storage','outputs'])]
        assert len(part) == len({(r['actor'],r['mask']) for r in part}) == 144
        for key in ('n','changed','certified','false_cert','n_gap_lt_2e4'):
            assert sum(int(r[key]) for r in part) == stat[key]
        assert stat['n'] == 36864 and stat['false_cert'] == 0
        assert stat['storage'] != 32 or stat['changed'] == 0
        for key in ('max_osc','max_prob_error'):
            assert max(float(r[key]) for r in part) == stat[key]
    print('Table IX and Fig. 7 verified against 1,728 actor/mask summaries.')

    updates = read_csv('updates.csv')
    assert len(updates) == 1023 and {int(r['bitmask']) for r in updates} == set(range(1,1024))
    hist = Counter()
    for r in updates:
        m = {j for j in range(10) if (int(r['bitmask']) >> j) & 1}
        new = m & {0,2,3}
        extra = len(new) - int(new == m)
        assert len(new) == int(r['added_ids'])
        assert extra == int(r['new_rows'])
        assert float(r['max_coefficient_error']) < 1e-12
        hist[extra] += 1
    assert [hist[i] for i in range(4)] == [130,384,382,127]
    print('Table VIII verified for all 1,023 added masks.')

    times = read_csv('timing.csv')
    assert len(times) == 3360 and len(summary['timing_us']) == 12
    blocks = defaultdict(list)
    checksums = defaultdict(set)
    for r in times:
        assert int(r['n']) == 300
        a = int(r['actor'])
        blocks[(r['mode'],r['variant'],a)].append(float(r['ns_per_call']))
        if r['mode'] == 'greedy':
            checksums[(a,r['rep'])].add(int(r['checksum']))
    assert len(checksums) == 280 and all(len(s)==1 for s in checksums.values())
    assert len(blocks)==480 and all(len(t)==7 for t in blocks.values())
    for r in summary['timing_us']:
        sample = [np.median(blocks[r['mode'],r['variant'],a])/1000 for a in range(40)]
        np.testing.assert_allclose(np.percentile(sample,[50,95]),[r['p50'],r['p95']],rtol=1e-12)
    print('Fig. 8 percentiles verified against 3,360 timing blocks.')

    orig = json.loads((D / 'reported.json').read_text(encoding='utf-8'))
    for k, center, factor, margin, slack in [('latency',1,100,5,[4.01,1.08]),('violation_pp',0,1,.5,[.406,.378])]:
        for (m,l,h), gap in zip(orig[k],slack):
            assert l <= m <= h
            assert abs(margin-factor*max(center-l,h-center)-gap) < 1e-10
    np.testing.assert_allclose(np.subtract(orig['H_pct'],orig['F_pct']),[10.9,2.6,-12.3])
    print('Table VI and Fig. 6 arithmetic checked using recorded summaries only.')

def check_algebra():
    rng = np.random.default_rng(182)
    mapping = [0,0,0,0,1,1,1,2,2,2]
    L = rng.normal(size=(4,10,129))
    B = rng.normal(size=(4,3,129))
    weights = np.array([.25,.125,.25,.375])
    def mix(z):
        return np.tensordot(weights,z,axes=1)
    F = fold(mix(L),mix(B),mapping)
    G = np.array([fold(x,y,mapping) for x,y in zip(L,B)])
    np.testing.assert_allclose(F,mix(G),atol=1e-14,rtol=1e-14)
    masks = [[1,4,5,6,7,8,9],[1,4,5,6,7,8],[4,6,7,8]]
    c = roundtrip(compile_head(F,masks,preferred=7))
    np.testing.assert_allclose(c.coeff,mix([compile_head(g,masks,preferred=7).coeff for g in G]),atol=1e-14)
    for m in ([2],[0,1,2],[3,4],[0,1,2,3,4]):
        c = roundtrip(apply_patch(c,patch(F,c,m)))
        masks.append(m)
        u = np.r_[rng.normal(size=128),1.]
        for ids in masks:
            pred = c.logits(ids,u)
            truth = F[ids] @ u
            np.testing.assert_allclose(pred-pred[0],truth-truth[0],atol=1e-12)
    print('Linear aggregation and sequential updates passed separate generated checks.')

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    check_data()
    check_algebra()
