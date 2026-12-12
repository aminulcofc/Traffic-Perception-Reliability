"""M3C-2B: fixed-source delayed-label feasibility, never updates the model."""
from pathlib import Path
import sys, json, hashlib, csv, argparse, time
from collections import defaultdict, Counter
from types import SimpleNamespace
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
import numpy as np
import torch
import cv2
from scripts.m3c import run_m3c2a_baseline_pilot as A
from src.trackguard_tta.corrective_supervision import CorrectiveHistory, proposal
from src.trackguard_tta.trajectory_evidence import History, iou

NAMES=('uncertainty','stationary','linear','interpolation','verified')
BASE=REPO/'experiments/milestone_3C_trackguard/M3C_2A_Baseline_Pilot_20261130_042041'
BASE_HASH='521db9bcb46090a0596e322a9064965b5075f2ae759a15c46c1829751a4499af'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg): A.check(ok,msg)

def verify():
    A.verify_dependencies()
    check(sha(Path(A.__file__))=='1a288054571f0b853e9685c59f8561bf45b5818f45ced44161adfa61d3ffcfd2','Baseline runner changed')
    check(sha(BASE/'pilot_summary.json')==BASE_HASH,'Baseline summary changed')
    check(sha(A.SPLIT)==A.SPLIT_HASH,'Split changed')
    manifest=json.loads((REPO/'docs/reproducibility/TRACKGUARD_M3C_2A_FREEZE.json').read_text(encoding='utf-8'))
    for group in ('source_files_sha256','closed_artifacts_sha256'):
        for rel,digest in manifest[group].items(): check(sha(REPO/rel)==digest.lower(),'Frozen artifact changed: '+rel)
    A.verify_inference_provenance(A.CKPT)
    with A.SPLIT.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    dev={r['sequence_name'] for r in rows if r['split']=='discovery'}
    check(len(dev)==40 and set(A.PILOT_SEQUENCES)<=dev,'Unauthorized sequence')

@torch.no_grad()
def predict(seq,root,model,path):
    check(seq in A.PILOT_SEQUENCES,'Unauthorized sequence')
    image_dir=root/'DETRAC-Images'/seq
    check(image_dir.resolve().is_relative_to((root/'DETRAC-Images').resolve()),'Image path escaped')
    images=sorted(image_dir.glob('img*.jpg'),key=lambda p:int(p.stem[3:]))
    check([int(p.stem[3:]) for p in images]==list(range(1,len(images)+1)) and len(images)>0,'Invalid frame inventory')
    tracker=A.PerClassByteTrack((0,1)); hist=History(3); corr=CorrectiveHistory(3)
    emitted=0
    with path.open('x',encoding='utf-8') as f:
        def emit(records):
            nonlocal emitted
            for r in records:
                emitted+=1; check(r['frame']==emitted,'Frame output order')
                for name in ('interpolation','verified'):
                    for p in r['strategies'][name]: check(p['left_frame']<r['frame']<p['verified_frame']<=r['frame']+3,'Causal bound violation')
                f.write(json.dumps(r,allow_nan=False)+'\n')
        for t,p in enumerate(images,1):
            image=cv2.imread(str(p)); check(image is not None,'Decode failure')
            shape=image.shape[:2]; x=A.preprocess_bgr_unfused(image,model); hw=tuple(x.shape[2:]); r,pad=A.transform(shape,hw)
            output=model(x)
            d=A.nms.non_max_suppression(output,conf_thres=A.CFG.conf,iou_thres=A.CFG.nms_iou,classes=None,agnostic=A.CFG.agnostic_nms,max_det=A.CFG.max_det,nc=0,end2end=False,rotated=False)[0].detach().cpu().numpy()
            boxes=A.to_original(d[:,:4],r,pad,shape); k=A.valid(boxes); boxes=boxes[k]; scores=d[k,4]; classes=d[k,5].astype(int)
            accepted=scores>=.25; pb=boxes[accepted]; pc=classes[accepted]; pi=A.to_input(pb,r,pad,hw); k=A.valid(pi); pb=pb[k]; pc=pc[k]; ps=scores[accepted][k]
            low=(scores>=.10)&(scores<.25)&np.isin(classes,[0,2]); lows=[proposal(c,b,s) for b,c,s in zip(boxes[low],classes[low],scores[low])]
            baselines={'uncertainty':lows}
            for name,items in [('stationary',A.stationary(hist,t,pb,pc,shape)),('linear',hist.candidates(t,pb,pc,shape))]:
                baselines[name]=[proposal(c,b,1/age,track_id=int(tid),age=int(age)) for c,tid,b,age in items]
            k=np.isin(classes,[0,2]); track=tracker.update(boxes[k],scores[k],np.where(classes[k]==2,1,0),shape)
            observed={}
            # Match tracker output to current accepted detections, rather than assuming output is high confidence.
            for primary,res in track.per_class.items():
                c={0:0,1:2}[primary]; idx=np.flatnonzero(pc==c); tb=np.asarray(res.output_boxes).reshape(-1,4)
                for i,j in A.match(tb,np.full(len(tb),c),pb[idx],pc[idx]):
                    observed[(c,int(res.output_track_ids[i]))]=(pb[idx[j]].copy(),float(ps[idx[j]]))
            emit(corr.step(t,shape,pb,pc,lows,observed,baselines,tensor_shape=hw)); hist.ingest(t,track)
            if t%256==0 or t==len(images): print(seq,'predicted',t,'/',len(images),flush=True)
        emit(corr.finish())
    check(emitted==len(images) and corr.max_pending<=4,'Bounded stream check failed')
    return len(images),corr.max_pending

def evaluate(seq,root,path,frames):
    xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml'
    check(xml.resolve().is_relative_to((root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML').resolve()),'XML path escaped')
    ann=A.parse_sequence_xml(xml); check(ann.sequence_name==seq,'XML mismatch')
    present=set(ann.xml_present_frames); check(present<=set(range(1,frames+1)),'XML frame outside stream')
    gt=defaultdict(list)
    for g in ann.primary_ground_truth: gt[g.frame_num].append(g)
    # All candidate thresholds fixed before data access. Curves diagnostic, not confirmatory.
    thresholds=[0.,.01,.025,.05,.075,.10,.15,.20,.25,.33,.5,.75,.9,1.]
    totals={n:[Counter() for _ in thresholds] for n in NAMES}; qualities={n:[] for n in NAMES}; evaluated=0
    with path.open(encoding='utf-8') as f:
        for line in f:
            rec=json.loads(line); t=rec['frame']
            if t not in present: continue
            evaluated+=1
            gb=np.asarray([g.box for g in gt[t]],np.float32).reshape(-1,4); gc=np.asarray([0 if g.class_id==0 else 2 for g in gt[t]],int)
            # Match the original pilot's valid transformed reference boxes exactly.
            h,w=rec['shape']; hw=tuple(rec['tensor_shape'])
            r,pad=A.transform((h,w),hw); k=A.valid(A.to_input(gb,r,pad,hw)); gb=gb[k]; gc=gc[k]
            pb=np.asarray(rec['pb'],np.float32).reshape(-1,4); pc=np.asarray(rec['pc'],int)
            pp=A.keep_predictions_outside_ignore(pb,ann.ignored_regions)
            matched=A.match(pb[pp],pc[pp],gb,gc); missed=set(range(len(gb)))-{j for _,j in matched}
            for name,items in rec['strategies'].items():
                cb=np.asarray([p['box'] for p in items],np.float32).reshape(-1,4); cc=np.asarray([p['cls'] for p in items],int); scores=np.asarray([p['score'] for p in items])
                cp=A.keep_predictions_outside_ignore(cb,ann.ignored_regions)
                for idx,threshold in enumerate(thresholds):
                    keep=cp&(scores>=threshold); b=cb[keep]; c=cc[keep]; pairs=A.match(b,c,gb,gc)
                    hits=[(i,j) for i,j in pairs if j in missed]
                    totals[name][idx].update(gt=len(gb),missed=len(missed),candidates=int(keep.sum()),candidate_matches=len(pairs),recovered=len(hits))
                    if idx==0:
                        qualities[name].extend(float(iou([b[i]],[gb[j]])[0,0]) for i,j in hits)
    check(evaluated==len(present),'Annotation coverage mismatch')
    return totals,qualities,evaluated,thresholds

def summary(c):
    def ratio(n,d): return c[n]/c[d] if c[d] else None
    precision=ratio('recovered','candidates')
    return dict(c,recovery=ratio('recovered','missed'),precision=precision,all_object_precision=ratio('candidate_matches','candidates'),incorrect_or_redundant_rate=None if precision is None else 1-precision)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--approve-pilot',action='store_true'); a=p.parse_args(); check(a.approve_pilot,'Approval required')
    verify(); A.temporal_tests(); check(torch.cuda.is_available(),'CUDA required')
    # Run persistent synthetic tests via runpy to avoid package-name collision with third-party tests.
    import runpy
    runpy.run_path(str(REPO/'tests/trackguard_tta/test_corrective_supervision.py'),run_name='__main__')
    root=a.data_root.resolve(); check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Unexpected data root')
    out=a.output_dir.resolve(); check(out.is_relative_to((REPO/'experiments/milestone_3C_trackguard').resolve()),'Output outside M3C'); out.mkdir(parents=True,exist_ok=False)
    deps=['src/trackguard_tta/corrective_supervision.py','tests/trackguard_tta/test_corrective_supervision.py','scripts/m3c/run_m3c2b_corrective_pilot_v1_1.py']
    protocol=dict(stage='M3C-2B',status='FROZEN_BEFORE_RUN',population=list(A.PILOT_SEQUENCES),source_sha256=sha(A.CKPT),baseline_summary_sha256=BASE_HASH,dependencies={r:sha(REPO/r) for r in deps},lag=3,pseudo_threshold=.25,low_interval='[.10,.25)',matching_iou=.5,interpolation_corroboration_iou=.5,strategies=list(NAMES),precision='matched missed objects / all evaluable proposals; redundant labels count as failures',gates=dict(precision=.90,recovery=.15,median_iou=.65,incorrect_or_redundant_rate=.10,matched_precision_gain=.05),curves='exploratory fixed score thresholds; no selection for confirmatory claims',protection_at_matched_coverage='NOT_EVALUATED',optimizer_steps=0)
    A.write_json(out/'protocol.json',protocol); print('Protocol frozen',flush=True)
    _,model,_=A.load_unfused_source_model(A.CKPT); model.requires_grad_(False); model.eval()
    base=json.loads((BASE/'pilot_summary.json').read_text(encoding='utf-8')); prior={r['sequence']:r for r in base['per_sequence']}
    pooled=None; qual={n:[] for n in NAMES}; reports=[]; start=time.perf_counter()
    for seq in A.PILOT_SEQUENCES:
        path=out/f'{seq}_predictions.jsonl'; frames,buffer=predict(seq,root,model,path)
        counts,q,evaluated,thresholds=evaluate(seq,root,path,frames)
        check(frames==prior[seq]['frames_processed'] and evaluated==prior[seq]['frames_evaluated'],'Frame parity failed')
        for name in ('uncertainty','stationary','linear'):
            for k in ('gt','missed','candidates','candidate_matches','recovered'):
                check(counts[name][0][k]==prior[seq]['strategies'][name][k],f'Baseline parity failed {seq} {name} {k}: {counts[name][0][k]} != {prior[seq]["strategies"][name][k]}')
        if pooled is None: pooled={n:[Counter() for _ in thresholds] for n in NAMES}
        for n in NAMES:
            for i,c in enumerate(counts[n]): pooled[n][i].update(c)
            qual[n].extend(q[n])
        report=dict(sequence=seq,frames_processed=frames,frames_evaluated=evaluated,max_pending_frames=buffer,predictions_sha256=sha(path),baseline_parity='PASS',strategies={n:dict(summary(counts[n][0]),median_matched_iou=float(np.median(q[n])) if q[n] else None) for n in NAMES})
        A.write_json(out/f'{seq}.json',report); reports.append(report); print('Sequence complete:',seq,flush=True)
    verify()
    curves={n:[dict(threshold=t,**summary(c)) for t,c in zip(thresholds,pooled[n])] for n in NAMES}
    results={n:dict(summary(pooled[n][0]),median_matched_iou=float(np.median(qual[n])) if qual[n] else None) for n in NAMES}
    v=results['verified']; gates={k:bool(v[k] is not None and (v[k]<=target if k=='incorrect_or_redundant_rate' else v[k]>=target)) for k,target in protocol['gates'].items() if k!='matched_precision_gain'}
    # No threshold tuning or unsupported matched-precision/protection claim.
    report=dict(status='M3C_2B_CORRECTIVE_LABEL_PILOT_COMPLETE',frames_processed=sum(r['frames_processed'] for r in reports),frames_evaluated=sum(r['frames_evaluated'] for r in reports),pooled=results,screening=gates,matched_precision_gain='NOT_ESTABLISHED',matched_coverage_protection='NOT_EVALUATED',full_G2_pass=False,precision_coverage_curves=curves,per_sequence=reports,elapsed_seconds=time.perf_counter()-start,optimizer_steps=0,interpretation='Exposed development population; label quality only; full G2 and learning not established.')
    A.write_json(out/'corrective_summary.json',report); print(json.dumps({k:v for k,v in report.items() if k not in ('per_sequence','precision_coverage_curves')},indent=2)); print('M3C-2B COMPLETE')
if __name__=='__main__': main()
