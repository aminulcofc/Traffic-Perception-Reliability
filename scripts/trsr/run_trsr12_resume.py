"""TRSR12 R2: reuse R1 YOLO11s tracks, preserve originals, serialize metrics safely."""
import argparse, hashlib, json, math, sys, runpy
from pathlib import Path
import numpy as np
import pandas as pd
import run_trsr12_testmat as routing

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else _sha(f)
def _sha(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def native(x):
    if isinstance(x,np.ndarray): return native(x.tolist())
    if isinstance(x,np.generic): return native(x.item())
    if isinstance(x,dict): return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [native(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def replace_once(s,old,new):
    if s.count(old)!=1: raise RuntimeError('Unexpected source pattern: '+old[:100])
    return s.replace(old,new,1)

def patch(s):
    s=replace_once(s,"tracker=PerClassByteTrack((0,1));parts=", "reuse=(model=='YOLO11s');tracker=None if reuse else PerClassByteTrack((0,1));parts=")
    start=s.index('                    result=tracker.update(')
    end=s.index('                    if n in present:',start)
    block=s[start:end]
    s=s[:start]+"                    if reuse:\n                        count=old_counts[seq,n] if n in present else 0\n                    else:\n"+''.join('    '+line for line in block.splitlines(keepends=True))+s[end:]
    s=replace_once(s,"payload=exp035.finalize_payload(parts);metrics=exp035.evaluate_saved_sequence(xml,payload)","""if reuse:
                with np.load(resume_dir/f'{model}_{seq}_tracks.npz',allow_pickle=False) as saved:
                    payload={k:saved[k] for k in saved.files}
            else:
                payload=exp035.finalize_payload(parts)
            metrics=exp035.evaluate_saved_sequence(xml,payload)""")
    s=replace_once(s,"summary[model]=dict(frames=len(df),detection=ap,tracking_per_class=tracking,tracking_overall=overall,count=counts)","summary[model]=native(dict(frames=len(df),detection=ap,tracking_per_class=tracking,tracking_overall=overall,count=counts))")
    return s

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--resume-dir',type=Path,required=True);a=p.parse_args()
    resume=a.resume_dir.resolve();out=Path(a.output_dir).resolve()
    if out.exists() or not resume.is_dir(): raise RuntimeError('Invalid resume/output directory')
    wrapper=Path(routing.__file__)
    if sha(wrapper).upper()!='5109CE2ACE6608B7457C2C29E907D7CF487036C8865374D04D8180CCC3FAD7EC': raise RuntimeError('R1 wrapper hash mismatch')
    runner=wrapper.with_name('run_trsr12_integrated.py')
    if sha(runner).upper()!=routing.RUNNER_HASH: raise RuntimeError('Original runner hash mismatch')
    protocol=json.loads((resume/'protocol.json').read_text(encoding='utf8'))
    if protocol['runner_sha256'].upper()!=routing.RUNNER_HASH: raise RuntimeError('Resume protocol mismatch')
    ids=json.loads((routing.REPO/'experiments/milestone_trsr/TRSR_09_Independent_Test40_20261212_004731/protocol.json').read_text(encoding='utf8'))['test']
    r=pd.read_csv(resume/'YOLO11s_frame_metrics.csv'); ref=pd.read_csv(routing.REPO/'experiments/milestone_trsr/TRSR_09_Independent_Test40_20261212_004731/frame_metrics.csv')
    cols=['sequence','frame','gt','fixed'];r=r.sort_values(cols[:2]).reset_index(drop=True);ref=ref.sort_values(cols[:2]).reset_index(drop=True)
    if len(r)!=56167 or r.duplicated(cols[:2]).any() or not r[cols].equals(ref[cols]) or set(r.sequence)!=set(ids) or r.tracked.isna().any() or (r.tracked<0).any() or (r.tracked%1!=0).any(): raise RuntimeError('R1 count parity failure')
    hashes={s:sha(resume/f'YOLO11s_{s}_tracks.npz') for s in ids}
    old_counts={(x.sequence,int(x.frame)):int(x.tracked) for x in r.itertuples(index=False)}
    source=patch(runner.read_text(encoding='utf8'));code=compile(source,str(runner),'exec')
    print('R1 YOLO11s frame parity and 40 track artifacts: PASS; reusing tracks',flush=True)
    original=runpy.run_path
    def intercept(path,run_name=None,**kw):
        if Path(path).resolve()!=runner.resolve(): return original(path,run_name=run_name,**kw)
        g=dict(__name__='__main__',__file__=str(runner),resume_dir=resume,old_counts=old_counts,native=native)
        exec(code,g);return g
    sys.argv=[str(wrapper),'--data-root',a.data_root,'--output-dir',str(out)]
    runpy.run_path=intercept
    try: routing.main()
    finally:
        runpy.run_path=original
        if out.is_dir():
            (out/'resume_provenance.json').write_text(json.dumps(dict(resume_dir=str(resume),resume_runner_sha256=sha(Path(__file__)),effective_source_sha256=hashlib.sha256(source.encode()).hexdigest(),R1_tracks_sha256=hashes,R1_frame_metrics_sha256=sha(resume/'YOLO11s_frame_metrics.csv'),scope='YOLO11s cached tracks reused; AP and tracking metrics recomputed; YOLOv8s fresh cached replay; nonfinite metrics serialized as null'),indent=2),encoding='utf8')
if __name__=='__main__':main()
