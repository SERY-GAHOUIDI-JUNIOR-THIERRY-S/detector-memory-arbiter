"""Main model (Detic + memory) against every method with per-sequence results (Table II of the letter).
Needs the per-frame results of the companion repository: set DPA_RESULTS to its results/ folder."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_tests as ST, stats_v2 as SV
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'results', 'target_runs')
SV.add_systems(RUNS, ['detic_mem', 'detic', 'deeplab_mem', 'pspnet_mem'])
out = {}
for ds in ('lasiesta', 'limu'):
    S = (ST.las_systems if ds == 'lasiesta' else ST.limu_systems)()
    comps = [c for c in S if c not in ('v2 Detic + memory', 'ZBS-p1')]
    res = ST.analyse(ds, 'v2 Detic + memory', comps, 1000, 10)
    out[ds] = res
    print(f'\n== {ds}')
    for r in res:
        extra = f"  W/L {r['wins']}/{r['losses']}  pHolm {r.get('p_holm', float('nan')):.3g}" if ds == 'lasiesta' else ''
        print(f"  {r['comp']:36s} {r['comp_mean']:.3f}  diff {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]{extra}")
json.dump(out, open(os.path.join(HERE, '..', 'results', 'stats', 'stats_all_main.json'), 'w'), indent=1)
