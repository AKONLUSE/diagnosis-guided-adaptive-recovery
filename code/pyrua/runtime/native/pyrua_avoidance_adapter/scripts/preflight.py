
import argparse
import importlib.util
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--detector',choices=['gmo-v2','motion','collect','off'],default=os.environ.get('AVOIDANCE_DETECTOR','gmo-v2'))
    args=parser.parse_args()
    missing=[m for m in ['numpy','scipy','PIL','robots.libero.tools','rpent.cli.main']
             if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit('missing existing baseline modules: '+', '.join(missing))
    if args.detector=='gmo-v2':
        path=Path(os.environ.get('AVOIDANCE_CALIBRATION',''))
        if not path.is_file():
            raise SystemExit('GMO needs AVOIDANCE_CALIBRATION from clean PyRUA motor traces; use collect to record them. No automatic detector fallback.')
        from avoidance.vendor.guardian_gmo_v2 import validate_calibration
        calibration=json.loads(path.read_text())
        validate_calibration(calibration)
        if calibration.get('backend')!='pyrua-rpent' or not calibration.get('nominal_xml'):
            raise SystemExit('a PyRUA profile with direct nominal model binding is required')
        if calibration.get('development_only') and os.environ.get('AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION')!='1':
            raise SystemExit('development-only profile requires explicit AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION=1')
    print(json.dumps(dict(status='PASS',detector=args.detector,planner_called=False,physical_steps=0)))


if __name__=='__main__':
    main()
