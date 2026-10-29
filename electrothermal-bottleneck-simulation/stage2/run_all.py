import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from .config import ROOT,RESULTS,SETTINGS,MATERIAL_CONSTANTS,STAGE1_SHA256,warn_materials

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description='Stage 2 reproducible electrothermal study')
    parser.add_argument('--part',choices=['reanalysis','verify','match','coupled','field','analysis','figures','all'],default='all')
    parser.add_argument('--fixed-current',action='store_true',help='Additional separate current-controlled run')
    parser.add_argument('--delta-t-refs',type=float,nargs='+')
    args=parser.parse_args()
    if args.delta_t_refs:
        if any(x<=0 for x in args.delta_t_refs): parser.error('Temperature rises must be positive')
        SETTINGS['deltaT_refs']=args.delta_t_refs
    if digest(ROOT/'stage1_electrothermal_simulation.py')!=STAGE1_SHA256:
        raise RuntimeError('Stage 1 SHA256 mismatch; original file must remain unchanged')
    warn_materials(); RESULTS.mkdir(exist_ok=True)
    manifest=dict(started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),timezone='Asia/Seoul',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
        python=platform.python_version(),platform=platform.platform(),
        packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','matplotlib','sympy','pytest']},
        settings=SETTINGS,material_constants=MATERIAL_CONSTANTS,
        stage1_sha256=STAGE1_SHA256,part=args.part,fixed_current=args.fixed_current,
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'stage2').glob('*.py'))},
        stages={},units={'current':'A/m','power':'W/m','conductance':'S/m','field':'kV/cm'},
        provenance='v2: built on supplied v1 ZIP history; original Stage 1 bytes preserved; v1 results untouched in results_stage2/')
    start=time.perf_counter()
    def execute(name,fn):
        print('Starting '+name,flush=True); t=time.perf_counter(); fn()
        manifest['stages'][name]={'seconds':time.perf_counter()-t,'status':'complete'}
        print('Finished '+name,flush=True)
    try:
        from . import stage1_reanalysis,verification,matching,coupled,fieldcoupled,analysis,figures,report
        tasks={'reanalysis':stage1_reanalysis.run,'verify':verification.run,'match':matching.run,'coupled':coupled.run,'figures':figures.run}
        for name,fn in tasks.items():
            if args.part in ('all',name):
                execute(name,fn)
                if name=='coupled':
                    execute('analysis',analysis.run)
                    if args.part=='all': execute('field',fieldcoupled.run); execute('field_analysis',analysis.run_field)
                    if args.fixed_current: execute('fixed_current',lambda:coupled.run(fixed_current=True))
        if args.part=='field': execute('field',fieldcoupled.run); execute('field_analysis',analysis.run_field)
        if args.part=='analysis':
            execute('analysis',analysis.run)
            if (RESULTS/'tables/field_coupled_results.csv').exists(): execute('field_analysis',analysis.run_field)
        if args.part in ['all','coupled','field','analysis','figures']: execute('report',report.run)
        manifest['status']='complete'
    except Exception as exc:
        manifest['status']='failed'; manifest['error']=repr(exc)
        raise
    finally:
        manifest['elapsed_seconds']=time.perf_counter()-start
        manifest['finished_at']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        manifest['result_sha256']={str(p.relative_to(RESULTS)):digest(p) for p in sorted(RESULTS.rglob('*')) if p.is_file() and p.name!='manifest.json'}
        (RESULTS/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__': main()
