"""Read the beta3 result, including an explicitly blocked model-audit result."""
import json
from pathlib import Path
import sys
import argparse

if __package__ in (None, ''):
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())))
from mobile_manipulator.project_paths import GENERATED_DIR


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log',type=Path)
    args=parser.parse_args()
    result=json.loads((GENERATED_DIR/'beta3_acceptance.json').read_text())
    if args.log:
        lines=args.log.read_text(errors='replace').splitlines()
        errors=[line for line in lines if 'Traceback (most recent call last)' in line
                or ('physx' in line.lower() and any(t in line.lower() for t in ('[error]','[fatal]','physx error','physx fatal')))]
        result['log_review']=dict(path=str(args.log),errors=errors,pass_test=not errors)
        result['full_log_review_pending']=False
        result['pass_test']=bool(result['pass_test'] and not errors)
        result['status']='PASS' if result['pass_test'] else 'FAIL'
        (GENERATED_DIR/'beta3_acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Beta3:', 'PASS' if result['pass_test'] else 'FAIL', result.get('status',''))
    print(result.get('reason',''))
    for stage,status in result.get('stages',{}).items():
        print(stage+':',status)
    return 0 if result['pass_test'] else 1


if __name__=='__main__':
    sys.exit(main())
