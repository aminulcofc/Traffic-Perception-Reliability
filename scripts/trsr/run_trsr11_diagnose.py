"""Post-hoc diagnostic only. No inference, fitting, or changes to prior artifacts."""
import argparse, csv, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from run_trsr08_probability_extract import match, selftest, sha, check
REPO=Path(__file__).resolve().parents[2]
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):
    with p.open('x',encoding='utf8') as f: json.dump(d,f,indent=2,allow_nan=False)
def stats(d,g,c,matcher=match):
    m=matcher(d,g,c); return int(m.sum()),len(d)-int(m.sum()),len(g)-int(m.sum())
def diagnostic(d,g,c,reg,keep):
    d=np.asarray(d,dtype=np.float32).reshape(-1,6); g=np.asarray(g,dtype=np.float32).reshape(-1,4); c=np.asarray(c,dtype=int)
    check(np.isfinite(d).all() and np.isin(d[:,5],[0,1]).all(),'Invalid detections')
    d=d[d[:,4]>=.25]; k=keep(d[:,:4],reg); kg=keep(g,reg); a=d[k]
    r=dict(raw=len(d),fixed=len(a),gt=len(g),gt_ignored=int((~kg).sum()),pred_ignored=int((~k).sum()))
    for name,dd,gg,cc in [('frozen',a,g,c),('raw',d,g,c),('symmetric',a,g[kg],c[kg])]:
        tp,fp,fn=stats(dd,gg,cc);r.update({name+'_tp':tp,name+'_fp':fp,name+'_fn':fn});check(len(dd)-len(gg)==fp-fn,'FP-FN identity')
    for j,name in enumerate(['car','bus']):
        dd=a[a[:,5]==j]; gg=g[c==j]; tp,fp,fn=stats(dd,gg,c[c==j]);r.update({name+'_gt':len(gg),name+'_pred':len(dd),name+'_tp':tp,name+'_fp':fp,name+'_fn':fn})
    return r
def aggregate(q):
    n=len(q);r={'frames':n,'mean_gt':float(q['gt'].mean()),'gt_ignored_fraction':float(q.gt_ignored.sum()/q['gt'].sum()) if q['gt'].sum() else None,'pred_ignored_per_frame':float(q.pred_ignored.mean())}
    for name,pred,gt in [('frozen',q.fixed,q['gt']),('raw',q.raw,q['gt']),('symmetric',q.fixed,q['gt']-q.gt_ignored),('car',q.car_pred,q.car_gt),('bus',q.bus_pred,q.bus_gt)]:
        tp,fp,fn=[int(q[name+'_'+k].sum()) for k in ['tp','fp','fn']];e=pred-gt
        r[name]={'mae':float(abs(e).mean()),'bias':float(e.mean()),'tp':tp,'fp':fp,'fn':fn,'fp_per_frame':fp/n,'fn_per_frame':fn/n,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(REPO));from src.ua_detrac.annotations import parse_sequence_xml
    from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    selftest();toy=diagnostic([[0,0,10,10,.9,0],[20,20,30,30,.8,1]],[[0,0,10,10],[20,20,30,30]],[0,1],[(0,0,10,10)],keep);check(toy['frozen_fn']==1 and toy['symmetric_fn']==0 and toy['raw_tp']==2,'ROI synthetic test')
    tr=REPO/'experiments/milestone_trsr';out=a.output_dir.resolve();check(out.is_relative_to(tr.resolve()) and not out.exists(),'Output path');root=a.data_root.resolve()
    d3=tr/'TRSR_03_Discovery40_20261211_211531';d9=tr/'TRSR_09_Independent_Test40_20261212_004731';d10=tr/'TRSR_10_CrossDetector_20261212_014314'; b7=tr/'TRSR_08B_Probability_20261212_000704'
    frozen=read(tr/'TRSR_09_Frozen_Validation/manifest.json');check(sha(tr/'TRSR_09_Frozen_Validation/manifest.json')=='4a6677a78fb86331362e14e496039ba207e731bf57322ec6d254714cde4621e6','Frozen manifest');
    for name,h in frozen['files'].items():check(sha(REPO/name)==h,'Frozen dependency '+name)
    check(sha(d9/'summary.json')=='d5a55799e7d96daf5685878f4f61b74dbb367f1e54e28cd816c58db817ce60a1','TRSR09 summary');s9=read(d9/'summary.json');check(sha(d9/'frame_metrics.csv')==s9['frame_metrics_sha256'],'TRSR09 frame metrics')
    idx=read(d3/'cache_index.json');reports={r['sequence']:r for r in read(d3/'expanded_summary.json')['per_sequence']};s7=read(b7/'summary.json');lock=read(d9/'prediction_lock.json');p10=read(d10/'protocol.json');s10=read(d10/'summary.json');check(sha(d10/'weights.json')==s10['weights_sha256'],'TRSR10 weights')
    dev=sorted(e['sequence'] for e in idx);test=sorted(frozen['test_ids']);check(len(dev)==len(test)==40 and not set(dev)&set(test) and dev==sorted(p10['development']) and test==sorted(p10['test']),'Population mismatch')
    entries={('YOLO11s','discovery'):{e['sequence']:(REPO/e['path'],e['sha256'],s7['xml_sha256'][e['sequence']],reports[e['sequence']]['processed']) for e in idx},('YOLO11s','test'):{s:(d9/f'{s}_predictions.jsonl',lock['hashes'][s]['prediction'],s9['xml_sha256'][s],None) for s in test}}
    for phase in ['discovery','test']:
        m=read(d10/f'{phase}_cache_manifest.json');entries['YOLOv8s',phase]={s:(d10/f'{s}_predictions.jsonl',v['prediction_sha256'],v['xml_sha256'],v['processed']) for s,v in m.items()}
    refs={('YOLO11s','discovery'):pd.read_csv(d3/'frame_metrics.csv').rename(columns={'low_count':'fixed'}),('YOLO11s','test'):pd.read_csv(d9/'frame_metrics.csv'),('YOLOv8s','discovery'):pd.read_csv(d10/'discovery_fit_frame_metrics.csv'),('YOLOv8s','test'):pd.read_csv(d10/'test_frame_metrics.csv')}
    out.mkdir(parents=True);write(out/'protocol.json',dict(stage='TRSR11',scope='post-hoc diagnostic on exposed populations',runner_sha256=sha(__file__),matching='same-class stable confidence greedy IoU >= .5',threshold=.25,roi='frozen prediction suppression; raw and symmetric counterfactual diagnostic only',density_bins=['0-5','6-10','11-15','16+'],inference=False,fitting=False))
    allrows=[];provenance=[]
    for (model,phase),paths in entries.items():
        ref=refs[model,phase]; ids=dev if phase=='discovery' else test;check(sorted(paths)==ids,'Cache manifest population');check(not ref.duplicated(['sequence','frame']).any(),'Duplicate refs');lookup={(r.sequence,int(r.frame)):(int(r.gt),int(r.fixed)) for r in ref[['sequence','frame','gt','fixed']].itertuples(index=False)}
        population=[];processed=0
        for seq in ids:
            raw,h,xh,expected=paths[seq];check(raw.resolve().is_relative_to(tr.resolve()) and raw.name==seq+'_predictions.jsonl','Cache path');check(sha(raw)==h,'Cache hash '+seq);xmlroot='Train' if phase=='discovery' else 'Test';xml=root/f'DETRAC-Annos/{xmlroot}-XML/DETRAC-{xmlroot}-Annotations-XML/{seq}.xml';check(sha(xml)==xh,'XML hash '+seq);ann=parse_sequence_xml(xml);check(ann.sequence_name==seq,'XML name');present=set(ann.xml_present_frames);gt=defaultdict(list)
            for obj in ann.primary_ground_truth:gt[obj.frame_num].append(obj)
            # Precompute reference boxes and masks once per frame; use identical evaluator for both populations.
            n=0;seen=set();rows=[]
            with raw.open(encoding='utf8') as f:
                for line in f:
                    rec=json.loads(line);n+=1;check(rec['frame']==n,'Frame order');key=(seq,n)
                    if n not in present:check(key not in lookup,'Missing annotation parity');continue
                    g=gt[n];r=diagnostic(rec['low'],[v.box for v in g],[v.class_id for v in g],ann.ignored_regions,keep);check((r['gt'],r['fixed'])==lookup[key],'Count parity '+str((model,phase,key)));seen.add(n);rows.append(dict(model=model,phase=phase,sequence=seq,frame=n,**r))
            check(seen==present and (expected is None or n==expected),'Coverage '+seq);processed+=n;population.extend(rows);provenance.append(dict(model=model,phase=phase,sequence=seq,cache_sha256=h,xml_sha256=xh,processed=n));print(model,phase,seq,n,'PASS',flush=True)
        check(len(population)==len(ref)==(53519 if phase=='discovery' else 56167) and processed==(54864 if phase=='discovery' else 56340),'Population coverage');allrows.extend(population)
        pd.DataFrame(population).to_csv(out/f'{model}_{phase}_frames.csv',index=False)
    df=pd.DataFrame(allrows);check(len(df)==219372,'Final coverage');df['density']=pd.cut(df['gt'],[-1,5,10,15,np.inf],labels=['0-5','6-10','11-15','16+']);summary={};groups=[]
    for (model,phase),q in df.groupby(['model','phase']):
        summary[model+'_'+phase]=aggregate(q)
        for key in ['sequence','density']:
            for label,g in q.groupby(key,observed=True):groups.append(dict(model=model,phase=phase,stratum=key,label=str(label),**{k:v for k,v in aggregate(g).items() if not isinstance(v,dict)},**{n+'_'+k:v for n,z in aggregate(g).items() if isinstance(z,dict) for k,v in z.items()}))
    pd.DataFrame(groups).to_csv(out/'strata_metrics.csv',index=False);write(out/'provenance.json',provenance);write(out/'summary.json',dict(status='TRSR11_COMPLETE',populations=summary,frames=len(df),no_inference=True,no_fitting=True));print(json.dumps(summary,indent=2));print('TRSR11 COMPLETE',flush=True)
if __name__=='__main__':main()
