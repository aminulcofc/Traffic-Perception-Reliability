"""Recover M3C-2B v1.1 summary from saved predictions; no inference or updates."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
import math

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.m3c import run_m3c2b_corrective_pilot_v1_1 as B


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.data_root.resolve(), args.output_dir.resolve()
    require(root.name.lower() == 'working' and root.parent.name.lower() == 'ua-detrac', 'Unexpected data root')
    require(out.is_relative_to((REPO/'experiments/milestone_3C_trackguard').resolve()) and out.name.startswith('M3C_2B_Corrective_Pilot_v1_1_'), 'Unexpected pilot directory')
    destination = out/'corrective_summary.json'
    require(not destination.exists(), 'Summary already exists; refusing overwrite')
    start = time.perf_counter()
    B.verify()
    protocol = load(out/'protocol.json')
    require(protocol['population'] == list(B.A.PILOT_SEQUENCES), 'Population mismatch')
    require(protocol['stage'] == 'M3C-2B' and protocol['status'] == 'FROZEN_BEFORE_RUN', 'Protocol mismatch')
    require(protocol['gates'] == dict(precision=.90,recovery=.15,median_iou=.65,incorrect_or_redundant_rate=.10,matched_precision_gain=.05), 'Unexpected screening gates')
    require(protocol['optimizer_steps'] == 0, 'Unexpected optimizer steps')
    require(protocol['baseline_summary_sha256'].lower() == B.BASE_HASH.lower(), 'Baseline hash mismatch')
    require(protocol['source_sha256'].lower() == B.sha(B.A.CKPT), 'Source hash mismatch')
    require(protocol['strategies'] == list(B.NAMES), 'Strategy mismatch')
    for rel,digest in protocol['dependencies'].items():
        require(B.sha(REPO/rel) == digest.lower(), 'Dependency changed: '+rel)
    base = load(B.BASE/'pilot_summary.json')
    prior = {r['sequence']:r for r in base['per_sequence']}
    reports, qual, hashes = [], {n:[] for n in B.NAMES}, {}
    pooled, thresholds = None, None
    for seq in B.A.PILOT_SEQUENCES:
        path, rp = out/f'{seq}_predictions.jsonl', out/f'{seq}.json'
        old = load(rp)
        require(old['sequence']==seq and old['baseline_parity']=='PASS', 'Invalid saved sequence report: '+seq)
        require(B.sha(path)==old['predictions_sha256'].lower(), 'Prediction fingerprint mismatch: '+seq)
        frames = old['frames_processed']
        require(frames==prior[seq]['frames_processed'], 'Frame count mismatch: '+seq)
        # Verify stream completeness and causality without detector inference.
        count=0
        with path.open(encoding='utf-8') as f:
            for count,line in enumerate(f,1):
                rec=json.loads(line)
                require(rec['frame']==count and set(rec['strategies'])==set(B.NAMES), 'Prediction stream mismatch: '+seq)
                for name in ('interpolation','verified'):
                    for p in rec['strategies'][name]:
                        require(p['left_frame']<count<p['verified_frame']<=count+3, 'Causal bound violation: '+seq)
        require(count==frames, 'Incomplete prediction stream: '+seq)
        counts,q,evaluated,ts = B.evaluate(seq,root,path,frames)
        require(evaluated==old['frames_evaluated']==prior[seq]['frames_evaluated'], 'Annotation coverage mismatch: '+seq)
        if pooled is None:
            thresholds=ts
            pooled={n:[Counter() for _ in ts] for n in B.NAMES}
        require(ts==thresholds, 'Curve threshold mismatch')
        for n in B.NAMES:
            calculated=dict(B.summary(counts[n][0]),median_matched_iou=float(B.np.median(q[n])) if q[n] else None)
            for k,v in calculated.items():
                saved=old['strategies'][n][k]
                if isinstance(v,float):
                    require(isinstance(saved,(float,int)) and math.isclose(v,saved,rel_tol=1e-12,abs_tol=1e-12), f'Saved metric mismatch: {seq}/{n}/{k}')
                else:
                    require(v==saved, f'Saved metric mismatch: {seq}/{n}/{k}')
            if n in ('uncertainty','stationary','linear'):
                for k in ('gt','missed','candidates','candidate_matches','recovered'):
                    require(counts[n][0][k]==prior[seq]['strategies'][n][k], f'Baseline parity mismatch: {seq}/{n}/{k}')
            for i,c in enumerate(counts[n]):
                pooled[n][i].update(c)
            qual[n].extend(q[n])
        reports.append(old)
        hashes[rp.name]=B.sha(rp)
        hashes[path.name]=B.sha(path)
        print('Recovered and verified:',seq,flush=True)
    B.verify()
    curves={n:[dict(threshold=t,**B.summary(c)) for t,c in zip(thresholds,pooled[n])] for n in B.NAMES}
    results={n:dict(B.summary(pooled[n][0]),median_matched_iou=float(B.np.median(qual[n])) if qual[n] else None) for n in B.NAMES}
    v=results['verified']
    gates={}
    for k,target in protocol['gates'].items():
        if k=='matched_precision_gain':
            continue
        value=v['median_matched_iou' if k=='median_iou' else k]
        gates[k]=bool(value is not None and (value<=target if k=='incorrect_or_redundant_rate' else value>=target))
    report=dict(status='M3C_2B_CORRECTIVE_LABEL_PILOT_COMPLETE',frames_processed=sum(r['frames_processed'] for r in reports),frames_evaluated=sum(r['frames_evaluated'] for r in reports),pooled=results,screening=gates,matched_precision_gain='NOT_ESTABLISHED',matched_coverage_protection='NOT_EVALUATED',full_G2_pass=False,precision_coverage_curves=curves,per_sequence=reports,elapsed_seconds=None,recovery_elapsed_seconds=time.perf_counter()-start,optimizer_steps=0,interpretation='Exposed development population; label quality only; full G2 and learning not established.',recovery=dict(reason='v1.1 summary KeyError median_iou; mapped to median_matched_iou',detector_inference_rerun=False,original_total_runtime_available=False,protocol_sha256=B.sha(out/'protocol.json'),runner_sha256=B.sha(Path(B.__file__)),recovery_script_sha256=B.sha(Path(__file__)),saved_artifacts_sha256=hashes))
    B.A.write_json(destination,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_sequence','precision_coverage_curves','recovery')},indent=2))
    print('M3C-2B SUMMARY RECOVERY: PASS')
    print(destination)

if __name__=='__main__':
    main()
