"""Compare rainy/restored predictions to clean-image predictions, not ground truth."""
import argparse
import csv
import hashlib
import json
import random
import statistics
from datetime import datetime
from pathlib import Path

SEVERITIES = ('Light', 'Medium', 'Heavy')
POLICIES = ('balanced', 'performance')
TRAFFIC = {'person','bicycle','car','motorcycle','bus','truck','traffic light','stop sign'}


def select_scenes(report):
    if report['status'] != 'completed' or report['processed_scenes'] != 110:
        raise ValueError('Use the complete 110-scene screening report')
    groups = sorted(report['details'], key=lambda x: x['scene_group_id'])
    if len(groups) != 110 or len({x['scene_group_id'] for x in groups}) != 110:
        raise ValueError('Invalid scene groups')
    pools = {'traffic': [], 'other': [], 'zero': []}
    for x in groups:
        ds = x['detector_result']['detections']
        if set(x['image_paths']) != {'No Rain', *SEVERITIES}:
            raise ValueError('Incomplete scene')
        cohort = 'traffic' if any(d['class_name'] in TRAFFIC for d in ds) else 'other' if ds else 'zero'
        pools[cohort].append(x)
    if [len(pools[k]) for k in ('traffic','other','zero')] != [10,40,60]:
        raise ValueError('Unexpected screening cohort counts')
    rng = random.Random(42)
    return [(k, x) for k in pools for x in (pools[k] if k == 'traffic' else rng.sample(pools[k],5))]


def agreement(reference, predictions):
    from vision.detection.detection_matching import compare_predictions
    c = compare_predictions(reference, predictions, 0.5)
    n, p, m = c['before_count'], c['after_count'], c['matched_count']
    return {'reference_count': n, 'prediction_count': p, 'matched': m,
            'missing_reference': n-m, 'extra_predictions': p-m,
            'reference_retention': m/n if n else None,
            'prediction_agreement': m/p if p else None,
            'agreement_f1': 2*m/(n+p) if n+p else None,
            'mean_matched_iou': c['mean_matched_iou'], 'matching': c}


def aggregate(rows):
    out = []
    for policy in POLICIES:
        for cohort in ('all','traffic','other','zero'):
            for severity in ('all', *SEVERITIES):
                subset = [r for r in rows if r['policy']==policy and (cohort=='all' or r['cohort']==cohort) and (severity=='all' or r['severity']==severity)]
                if not subset:
                    continue
                item = {'policy':policy,'cohort':cohort,'severity':severity,'images':len(subset)}
                for phase in ('rainy','restored'):
                    n,p,m = (sum(r[f'{phase}_{k}'] for r in subset) for k in ('reference_count','prediction_count','matched'))
                    item.update({f'{phase}_reference_count':n,f'{phase}_prediction_count':p,f'{phase}_matched':m,
                                 f'{phase}_missing_reference':n-m,f'{phase}_extra_predictions':p-m,
                                 f'{phase}_micro_retention':m/n if n else None,
                                 f'{phase}_micro_agreement':m/p if p else None,
                                 f'{phase}_micro_f1':2*m/(n+p) if n+p else None})
                for key in ('delta_psnr','delta_ssim'):
                    values=[r[key] for r in subset if r[key] is not None]
                    item[f'mean_{key}']=statistics.mean(values) if values else None
                item['rainy_bypass_count']=sum(r['selected_model']=='bypass' for r in subset)
                out.append(item)
    return out


def write_json(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)


def write_csv(path, rows):
    if rows:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screening',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=20)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args()
    if not 1<=args.limit<=20: parser.error('--limit must be 1 through 20')
    from vision.pipeline.adaptive_vision import run_pipeline, make_detector, read_rgb, clear_memory
    from vision.deraining.phase2_policy import select_restoration_policy
    source=args.screening.read_bytes(); screen=json.loads(source)
    if screen['detector']!='high' or screen['confidence_threshold']!=0.5 or screen['device']!=args.device:
        raise ValueError('Screening and evaluation must use same detector settings and device')
    selected=select_scenes(screen)[:args.limit]
    for _,scene in selected:
        for path in scene['image_paths'].values():
            if not Path(path).is_file(): raise FileNotFoundError(path)
    out=Path('outputs/paired_detection')/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    records=[]; report={'status':'in_progress','screening_sha256':hashlib.sha256(source).hexdigest(),'device':args.device,'seed':42,'selected_scenes':[{'cohort':c,'scene_group_id':s['scene_group_id']} for c,s in selected], 'expected_rows':len(selected)*6,'ground_truth_available':False,'training_performed':False,'test_split_used':False,'detector':'high','confidence_threshold':0.5,'iou_threshold':0.5}
    unique_runs=0
    try:
        for cohort, scene in selected:
            group=scene['scene_group_id']; paths=scene['image_paths']; clean=read_rgb(paths['No Rain'])
            for severity in SEVERITIES:
                original=read_rgb(paths[severity])
                if original.size!=clean.size: raise ValueError(f'Mismatched pair: {group} {severity}')
                balanced=run_pipeline(paths[severity],reference_path=paths['No Rain'],device=args.device,policy='balanced',detection=False); unique_runs+=1
                bd=balanced['report']['severity']['decision']; raw=tuple(bd['raw_probabilities'][n] for n in ('No Rain',*SEVERITIES))
                pd=select_restoration_policy(raw,policy='performance')
                shared=pd['selected_model']==bd['selected_model']
                performance=balanced if shared else run_pipeline(paths[severity],reference_path=paths['No Rain'],device=args.device,policy='performance',detection=False)
                unique_runs+=int(not shared)
                if performance['report']['restoration']['model']!=pd['selected_model']: raise RuntimeError('Performance route mismatch')
                detector=make_detector('high',args.device)
                try:
                    detector.warmup(iterations=2)
                    def detect(image):
                        result, annotated=detector.detect(source=image,threshold=0.5)
                        if list(result['image_size'])!=list(clean.size): raise ValueError('Detection dimensions mismatch')
                        return result, annotated
                    ref, ref_image=detect(clean); rainy, rainy_image=detect(original)
                    b, b_image=detect(balanced['images']['restored'])
                    p,p_image=(b,b_image) if shared else detect(performance['images']['restored'])
                finally:
                    detector.model=None; del detector; clear_memory(args.device)
                case=out/group.replace(':','_')/severity; case.mkdir(parents=True)
                for name,image in [('clean_annotated',ref_image),('rainy_annotated',rainy_image),('balanced_annotated',b_image),('performance_annotated',p_image)]: image.save(case/f'{name}.png')
                rainy_ag=agreement(ref['detections'],rainy['detections'])
                details={'clean':ref,'rainy':rainy,'rainy_agreement':rainy_ag,'screening_clean_agreement':agreement(scene['detector_result']['detections'],ref['detections']), 'policies':{}}
                for policy,result,det in [('balanced',balanced,b),('performance',performance,p)]:
                    rr=result['report']; metrics=rr['reference_metrics']; a=agreement(ref['detections'],det['detections'])
                    row={'scene_group_id':group,'cohort':cohort,'severity':severity,'policy':policy,'predicted_severity':rr['severity']['decision']['predicted_severity'],'selected_model':rr['restoration']['model'],'reused_output':policy=='performance' and shared,'delta_psnr':metrics['delta_psnr'],'delta_ssim':metrics['delta_ssim'],'restored_psnr':metrics['restored']['psnr_db'],'restored_ssim':metrics['restored']['ssim']}
                    for prefix,ag in [('rainy',rainy_ag),('restored',a)]:
                        row.update({f'{prefix}_{k}':v for k,v in ag.items() if k!='matching'})
                    details['policies'][policy]={'decision':pd if policy=='performance' else bd,'restoration':rr['restoration'],'reference_metrics':metrics,'detection':det,'agreement':a,'reused_output':row['reused_output']}
                    records.append(row)
                write_json(case/'report.json',details)
                write_csv(out/'per_image.csv',records)
                print(f'{group} | {severity} | balanced={bd["selected_model"]} | performance={pd["selected_model"]} | rows={len(records)}',flush=True)
        report['status']='completed'
    except Exception as exc:
        report.update(status='failed',error=str(exc)); raise
    finally:
        report.update(processed_rows=len(records),unique_pipeline_runs=unique_runs)
        write_csv(out/'summary.csv',aggregate(records)); write_json(out/'report.json',report)
        print('Output:',out,'\nStatus:',report['status'])


if __name__=='__main__': main()
