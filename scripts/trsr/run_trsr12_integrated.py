"""TRSR12 cached integrated ITS evaluation; no detector inference or fitting."""
import argparse,json,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from run_trsr09_validate import sha,read,write,require
REPO=Path(__file__).resolve().parents[2]
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(REPO))
    from src.ua_detrac.annotations import parse_sequence_xml
    from src.ua_detrac.evaluator import keep_predictions_outside_ignore as keep,evaluate_sequence_predictions,aggregate_sequence_results
    from src.ua_detrac.metrics import summarize_ap
    from scripts.run_exp035.tracking_adapter import PerClassByteTrack,verify_bytetrack_provenance
    import scripts.run_exp035.run_exp035 as exp035
    tr=REPO/'experiments/milestone_trsr';out=a.output_dir.resolve()
    require(out.is_relative_to(tr.resolve()) and not out.exists(),'Output path')
    d9=tr/'TRSR_09_Independent_Test40_20261212_004731';d10=tr/'TRSR_10_CrossDetector_20261212_014314'
    d11=tr/'TRSR_11_Mechanistic_Diagnosis_20261212_024601'
    require(sha(d11/'provenance.json')=='256ef0d16cd57598eeae6346e3cecb0540bef3669a622a69a0310704ce9f0fb1','TRSR11 provenance')
    prov=read(d11/'provenance.json');tracker_prov=verify_bytetrack_provenance()
    for name,h in {'run_exp035.py':'540D50DFF05DF34E794CD00040F9A317A1BA341F8DB4FE074C41C335E6BE3739','tracking_adapter.py':'A42392F2B5F9217DE61C221AA5AF760B9373A63103F2D156195C72E83976F3DB','tracking_gt.py':'5F276BB4F69445D367B45CA4241F9AD2FD43C16ABC57C44C6E2541D082FA46A3','tracking_metrics.py':'9D925FAFB071E3B88295317515BE8144289EE72957194F01241DC9DAF50704A3'}.items():
        require(sha(REPO/'scripts/run_exp035'/name).upper()==h,'Frozen tracking dependency '+name)
    out.mkdir(parents=True)
    write(out/'protocol.json',dict(stage='TRSR12',scope='secondary cached replay on exposed Test40',tracker=tracker_prov,tracker_input='all cached primary detections, no ROI filtering before tracking; stock thresholds',count='ROI-filtered current output tracks; frozen all eligible GT',AP='frozen evaluator, cached confidence floor .001',no_inference=True,no_fitting=True,runner_sha256=sha(__file__)))
    summary={}
    for model,root,refpath in [('YOLO11s',d9,d9/'frame_metrics.csv'),('YOLOv8s',d10,d10/'test_frame_metrics.csv')]:
        entries=sorted([x for x in prov if x['model']==model and x['phase']=='test'],key=lambda x:x['sequence'])
        require(len(entries)==40,'Test coverage')
        ref=pd.read_csv(refpath); lookup={(r.sequence,int(r.frame)):(int(r.gt),int(r.fixed)) for r in ref[['sequence','frame','gt','fixed']].itertuples(index=False)}
        rows=[];detections=[];tm={c:{} for c in ('car','bus')};seqrows=[]
        for item in entries:
            seq=item['sequence'];raw=root/f'{seq}_predictions.jsonl';xml=a.data_root/'DETRAC-Annos/Test-XML/DETRAC-Test-Annotations-XML'/f'{seq}.xml'
            require(sha(raw)==item['cache_sha256'] and sha(xml)==item['xml_sha256'],'Input hash '+seq)
            ann=parse_sequence_xml(xml);present=set(ann.xml_present_frames);gt=defaultdict(int)
            for v in ann.primary_ground_truth:gt[v.frame_num]+=1
            tracker=PerClassByteTrack((0,1));parts={c:{k:[] for k in ('frame_nums','boxes','track_ids','confidences')} for c in ('car','bus')};pred={};local=[];n=0
            with raw.open(encoding='utf8') as f:
                for line in f:
                    r=json.loads(line);n+=1;require(r['frame']==n,'Frame order')
                    d=np.asarray(r['low'],dtype=np.float32).reshape(-1,6)
                    result=tracker.update(d[:,:4],d[:,4],d[:,5],orig_shape=(540,960))
                    count=0
                    for c,name in [(0,'car'),(1,'bus')]:
                        q=result.per_class[c];k=len(q.output_track_ids)
                        if k:
                            parts[name]['frame_nums'].append(np.full(k,n,dtype=np.int32));parts[name]['boxes'].append(q.output_boxes);parts[name]['track_ids'].append(q.output_track_ids);parts[name]['confidences'].append(q.output_confidences)
                            count+=int(keep(q.output_boxes,ann.ignored_regions).sum())
                    if n in present:
                        fixed=int(((d[:,4]>=.25)&keep(d[:,:4],ann.ignored_regions)).sum());require((gt[n],fixed)==lookup[seq,n],'Count parity')
                        pred[n]=dict(boxes=d[:,:4],confidences=d[:,4],classes=d[:,5]);local.append(dict(sequence=seq,frame=n,gt=gt[n],fixed=fixed,tracked=count))
            require(n==item['processed'] and len(local)==len(present),'Sequence coverage')
            detections.append(evaluate_sequence_predictions(ann,pred))
            payload=exp035.finalize_payload(parts);metrics=exp035.evaluate_saved_sequence(xml,payload)
            for c in tm:tm[c][seq]=metrics[c]
            np.savez_compressed(out/f'{model}_{seq}_tracks.npz',**payload)
            q=pd.DataFrame(local);rows.extend(local);seqrows.append(dict(sequence=seq,frames=len(q),fixed_mae=float(abs(q.fixed-q['gt']).mean()),tracked_mae=float(abs(q.tracked-q['gt']).mean())))
            print(model,seq,n,'PASS',flush=True)
        df=pd.DataFrame(rows);require(len(df)==56167 and df['gt'].sum()==620340,'Population parity')
        df.to_csv(out/f'{model}_frame_metrics.csv',index=False);pd.DataFrame(seqrows).to_csv(out/f'{model}_sequence_metrics.csv',index=False)
        ap=aggregate_sequence_results(detections);ap=summarize_ap(ap['correct'],ap['confidences'],ap['pred_classes'],ap['target_classes'])
        agg={c:exp035.combine_sequence_metric_results(v) for c,v in tm.items()}
        overall=exp035.combine_classes_detection_averaged(agg)
        # Use historical headline formatter for class-specific tracking results.
        tracking={c:exp035.aggregate_metric_headline(v) for c,v in agg.items()}
        # overall may be a dictionary of scalars or metric result, as in historical runner.
        overall=exp035.aggregate_metric_headline(overall)
        counts={}
        for c in ['fixed','tracked']:
            e=df[c]-df['gt'];counts[c]=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e.astype(float)**2).mean())),bias=float(e.mean()))
        summary[model]=dict(frames=len(df),detection=ap,tracking_per_class=tracking,tracking_overall=overall,count=counts)
        write(out/f'{model}_summary.json',summary[model]);print(json.dumps(summary[model],indent=2),flush=True)
    write(out/'summary.json',dict(status='TRSR12_COMPLETE',models=summary,no_inference=True,no_fitting=True));print('TRSR12 COMPLETE')
if __name__=='__main__':main()
