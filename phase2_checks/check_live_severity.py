"""Compare live E3 inference against saved development predictions."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from vision.severity_phase2.inference import SeverityPredictor

CLASSES = ('No Rain', 'Light', 'Medium', 'Heavy')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--scene', default='RealRain-1k:831')
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--policy', choices=('balanced','performance','assisted','original'), default='original')
    args = p.parse_args()
    with args.predictions.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['scene_group_id']==args.scene]
    if len(rows)!=4 or {r['actual_severity'] for r in rows}!=set(CLASSES):
        raise ValueError('Expected exactly four severity variants for selected scene.')
    output = Path('outputs/live_severity_checks') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    report = {'scene': args.scene, 'policy': args.policy, 'status':'in_progress', 'results':[], 'training_performed':False}
    predictor = SeverityPredictor(args.device)
    try:
        for row in sorted(rows,key=lambda r:CLASSES.index(r['actual_severity'])):
            result = predictor.predict(row['image_path'], policy=args.policy)
            decision = result['decision']
            error = max(abs(decision['raw_probabilities'][name]-float(row[f'probability_{i}'])) for i,name in enumerate(CLASSES))
            same = decision['predicted_severity']==row['predicted_severity']
            result.update(actual_severity=row['actual_severity'], image_path=row['image_path'], saved_prediction=row['predicted_severity'], max_probability_error=error, label_matches=same, parity_passed=same and error<=2e-4)
            report['results'].append(result)
            print(f"{row['actual_severity']} | predicted={decision['predicted_severity']} | route={decision['selected_model']} | error={error:.8g} | parity={result['parity_passed']}",flush=True)
        report['status']='completed' if all(r['parity_passed'] for r in report['results']) else 'parity_failed'
    except Exception as e:
        report.update(status='failed', error=str(e))
        raise
    finally:
        predictor.unload()
        report['model_unloaded']=predictor.model is None
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print('Output:',output)
    print('Status:',report['status'])
    if report['status']!='completed':
        raise SystemExit(1)

if __name__=='__main__':
    main()
