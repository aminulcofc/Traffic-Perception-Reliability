"""TRSR-05: static-region-conditioned low-detector features, no inference.
Uses benchmark static ignored regions as explicit scene configuration, never frame labels
for feature generation. Offline count parity is checked after feature generation.
"""
import argparse,csv,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[2]
SUMMARY='454b2f6ab23d1761556ec5d431d263f67a416c9747d16537c703dceb1cbe311a'
INDEX='5054200ed2e6144cb7adee7f7270adb7568beeac28c824112277beb7f7041b2c'
METRICS='b23ae432dcd6bea3ed6ec591e91d5516505143923073ae14a17a747fd2844ec7'
SPLIT='experiments/milestone_3B_update_quality/analysis/M3B-A/sequence_split.csv'
SPLIT_HASH='32fe324df942a2e12127bf6836c846fa5036a3660387406845e69e10c32d3b21'
THRESHOLDS=(.10,.15,.20,.25,.30,.40,.50,.60,.70,.80,.90)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1048576),b''): h.update(c)
    return h.hexdigest()
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def write(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,allow_nan=False)
def extract(d,regions,keep,prev):
    d=np.asarray(d,dtype=np.float32).reshape(-1,6);check(np.isfinite(d).all(),'Nonfinite boxes');check(np.isin(d[:,5],[0,1]).all(),'Class mapping');d=d[d[:,4]>=.10];d=d[keep(d[:,:4],regions)];a=d[d[:,4]>=.25];s=a[:,4];area=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]);n=len(a)
    f=dict(roi_count=n,roi_car=int((a[:,5]==0).sum()),roi_bus=int((a[:,5]==1).sum()),roi_low_conf=int((d[:,4]<.25).sum()),roi_mean_conf=float(s.mean()) if n else 0.,roi_q25_conf=float(np.quantile(s,.25)) if n else 0.,roi_median_area_px=float(np.median(area)) if n else 0.,roi_count_change=0 if prev is None else n-prev,roi_soft_count=float(d[:,4].sum(dtype=np.float64)))
    for t in THRESHOLDS:
        k=int(round(t*100)); mask=d[:,4]>=t;f[f'roi_n_ge_{k:02d}']=int(mask.sum());f[f'roi_car_ge_{k:02d}']=int((mask&(d[:,5]==0)).sum());f[f'roi_bus_ge_{k:02d}']=int((mask&(d[:,5]==1)).sum())
    return f,n

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--cache-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--approve-static-roi',action='store_true');a=p.parse_args();check(a.approve_static_roi,'Static ROI assumption requires approval')
    sys.path.insert(0,str(REPO));from src.ua_detrac.geometry import xml_ltwh_to_xyxy;from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep
    root=a.data_root.resolve();cache=a.cache_dir.resolve();out=a.output_dir.resolve();trsr=(REPO/'experiments/milestone_trsr').resolve();check(cache.is_relative_to(trsr) and out.is_relative_to(trsr),'Use TRSR directories');check(root.name.lower()=='working' and root.parent.name.lower()=='ua-detrac','Unexpected dataset root')
    for n,h in [('expanded_summary.json',SUMMARY),('cache_index.json',INDEX),('frame_metrics.csv',METRICS)]:check(sha(cache/n)==h,'Frozen artifact changed: '+n)
    check(sha(REPO/SPLIT)==SPLIT_HASH,'Split changed');split=list(csv.DictReader((REPO/SPLIT).open(encoding='utf-8-sig',newline='')));dev={r['sequence_name'] for r in split if r['split']=='discovery'};check(len(dev)==40,'Discovery count')
    summary=json.loads((cache/'expanded_summary.json').read_text(encoding='utf8'));idx=json.loads((cache/'cache_index.json').read_text(encoding='utf8'));reports={r['sequence']:r for r in summary['per_sequence']};check(len(idx)==40 and set(reports)==dev and {r['sequence'] for r in idx}==dev,'Population mismatch')
    protocol=json.loads((cache/'protocol.json').read_text(encoding='utf8'));check(sha(cache/'protocol.json')=='e7ff484d3bee573c958ec9d3b7a8caf0bd0dad619eea74d201e5eb9974d4d532','TRSR03 protocol changed')
    for name in ['src/ua_detrac/geometry.py','src/ua_detrac/evaluator.py']:check(sha(REPO/name)==protocol['dependencies'][name],'Geometry dependency changed')
    toy=np.array([[0,0,10,10,.8,0],[20,20,30,30,.3,1],[20,20,30,30,.15,1]],dtype=np.float32);f,_=extract(toy,[(0.,0.,10.,10.)],keep,None);check(f['roi_count']==1 and f['roi_bus']==1 and f['roi_low_conf']==1,'Synthetic ROI check');print('Synthetic ROI test: PASS',flush=True)
    out.mkdir(parents=True,exist_ok=False);write(out/'protocol.json',dict(stage='TRSR-05 static ROI feature cache',source_summary_sha256=SUMMARY,source_index_sha256=INDEX,source_metrics_sha256=METRICS,runner_sha256=sha(__file__),population=sorted(dev),region_source='sequence-level benchmark ignored_region metadata; configured scene assumption, not automatically estimated',ignore_rule='frozen union-area overlap >= 0.50',thresholds=THRESHOLDS,features='low branch only; current and preceding chronological frames',ground_truth='not used to generate features; offline parity check only'))
    counts={};regions_meta={};total=0;featurepath=out/'roi_all_frame_features.csv'
    with featurepath.open('x',encoding='utf8',newline='') as dest:
        writer=None
        for entry in sorted(idx,key=lambda e:e['sequence']):
            seq=entry['sequence'];raw=(REPO/entry['path']).resolve();check(raw.is_relative_to(trsr) and raw.name==seq+'_predictions.jsonl','Unexpected cache path');check(sha(raw)==entry['sha256']==reports[seq]['predictions_sha256'],'Prediction cache changed '+seq)
            xml=root/'DETRAC-Annos/Train-XML/DETRAC-Train-Annotations-XML'/f'{seq}.xml';tree=ET.parse(xml).getroot();check(tree.tag=='sequence' and tree.attrib['name']==seq,'XML sequence mismatch');regions=[];invalid=0
            for b in tree.findall('ignored_region/box'):
                try:regions.append(xml_ltwh_to_xyxy(*(float(b.attrib[k]) for k in ('left','top','width','height'))))
                except ValueError:invalid+=1
            regions_meta[seq]=dict(boxes=regions,invalid=invalid);prev=None;n=0
            with raw.open(encoding='utf8') as src:
                for line in src:
                    rec=json.loads(line);n+=1;check(rec['frame']==n,'Noncontiguous prediction stream');f,prev=extract(rec['low'],regions,keep,prev);row=dict(sequence=seq,frame=n,**f)
                    if writer is None:writer=csv.DictWriter(dest,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);counts[(seq,n)]=f['roi_count']
            check(n==reports[seq]['processed'],'Frame count changed');total+=n;print(seq,n,'ROI features complete',flush=True)
    # Only after generation, open frame metrics and compare annotation-present counts.
    n=0
    with (cache/'frame_metrics.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            check(counts[(r['sequence'],int(r['frame']))]==int(r['low_count']),'ROI count parity failed '+r['sequence']+':'+r['frame']);n+=1
    check(total==54864 and n==53519,'Coverage mismatch');write(out/'static_regions.json',regions_meta);write(out/'roi_summary.json',dict(status='TRSR_05_ROI_CACHE_COMPLETE',frames_processed=total,frames_count_parity=n,feature_sha256=sha(featurepath),region_sha256=sha(out/'static_regions.json'),detector_inference_rerun=False,independent_test_access=False));print('TRSR-05 ROI CACHE COMPLETE',flush=True)
if __name__=='__main__':main()
