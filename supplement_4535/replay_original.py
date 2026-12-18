"""CPU replay of original-reader calculations in an isolated temporary directory."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,math,os,shutil,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
INPUT=ROOT/'replay_inputs'
JOBS={'calibration':'check_calibration.py','checks':'diagnostics.py','cohorts':'check_cohorts.py','selection':'recheck.py'}
def same(a,b):
    if a==b:return True
    if str(a).startswith('[') and str(b).startswith('['):
        left,right=json.loads(a),json.loads(b)
        return len(left)==len(right) and all(same(u,v) for u,v in zip(left,right))
    try:return math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-7)
    except (TypeError,ValueError):return False
def compare(expected,actual):
    def rows(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
    a,b=rows(expected),rows(actual)
    if len(a)!=len(b):raise ValueError((expected,len(a),len(b)))
    for i,(x,y) in enumerate(zip(a,b)):
        if len(x)!=len(y):raise ValueError((expected,i))
        for j,(u,v) in enumerate(zip(x,y)):
            if not same(u,v):raise ValueError((expected.name,i,a[0][j],u,v))
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--only',choices=[*JOBS,'cost','decomposition'])
    args.add_argument('--out',type=Path,default=ROOT/'replay/original')
    opts=args.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    with tempfile.TemporaryDirectory(dir=opts.out) as work:
        wd=Path(work).resolve()
        for rel,checksum in json.loads((INPUT/'sha256.json').read_text()).items():
            dest=(wd/rel).resolve()
            if not dest.is_relative_to(wd):raise ValueError(rel)
            raw=gzip.decompress((INPUT/(rel+'.gz')).read_bytes())
            if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError(rel)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(raw)
        shutil.copyfile(INPUT/'official_flags.json',wd/'data/official_flags.json')
        for group,files in [('cost',['cost_baseline_prompt_audit','ranking_only_cost_audit']),
                            ('decomposition',['decomposition_audit_20261015','calibration_scale_audit_20261016','repair_value_audit_20261016'])]:
            if opts.only and opts.only!=group:continue
            target=opts.out/group
            target.mkdir(exist_ok=True)
            for name in files:
                script=Path('experiments/www')/(name+'.py')
                shutil.copyfile(ROOT/script,wd/script)
                subprocess.run([sys.executable,'-B',str(wd/script)],cwd=wd,env=env,check=True)
            for p in (ROOT/'results/www').glob('*.csv'):
                if p.name.startswith('cost_')!=(group=='cost'):continue
                actual=wd/'results/www'/p.name
                compare(p,actual)
                shutil.copyfile(actual,target/p.name)
            if group=='cost':
                path=Path('results/www/ranking_only_cost_20261016.json')
                report=json.loads((wd/path).read_text())
                baseline=json.loads((ROOT/path).read_text())
                if report['runs']!=baseline['runs'] or report['summary']!=baseline['summary']:
                    raise ValueError('Cached query counts changed')
                shutil.copyfile(wd/path,target/path.name)
            print(group,'verified',flush=True)
        for job,file in JOBS.items():
            if opts.only and opts.only!=job:continue
            rel=Path('rebuttal_4535')/job
            workdir=wd/rel
            workdir.mkdir(parents=True)
            shutil.copyfile(ROOT/rel/file,workdir/file)
            target=opts.out/job
            target.mkdir(exist_ok=True)
            subprocess.run([sys.executable,'-B',str(workdir/file)],cwd=wd,env=env,check=True)
            for p in sorted(workdir.glob('*')):
                if p.suffix in ['.csv','.json']:shutil.copyfile(p,target/p.name)
            tables=list((ROOT/rel).glob('*.csv'))
            for p in tables:compare(p,workdir/p.name)
            print(job,len(tables),'tables verified',flush=True)
if __name__=='__main__':main()
