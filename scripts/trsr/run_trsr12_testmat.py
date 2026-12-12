"""TRSR12 Test-MAT routing fix; original frozen sources remain unchanged."""
import sys, runpy, hashlib, json, argparse, importlib.abc, importlib.machinery
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPECTED = {
    'run_exp035.py': '540D50DFF05DF34E794CD00040F9A317A1BA341F8DB4FE074C41C335E6BE3739',
    'tracking_gt.py': '5F276BB4F69445D367B45CA4241F9AD2FD43C16ABC57C44C6E2541D082FA46A3',
}
RUNNER_HASH = '9191C5157E7D2A5B55B52D4616A87F85FC63A60C69515E443484F89DEC236A4E'
REPLACEMENTS = {'Train-MAT': 'Test-MAT', 'DETRAC-Train-Annotations-MAT': 'DETRAC-Test-Annotations-MAT'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def patch_source(source):
    for old, new in REPLACEMENTS.items():
        source = source.replace(old, new)
    return source

class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        path = Path(self.path).resolve()
        print('Test-MAT routing active:', fullname, flush=True)
        return compile(PATCHED[path], str(path), 'exec')

class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit('.', 1)[-1] not in ('tracking_gt', 'run_exp035'):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.origin and Path(spec.origin).resolve() in PATCHED:
            spec.loader = Loader(fullname, spec.origin)
            return spec
        return None

PATCHED = {}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    runner=Path(__file__).with_name('run_trsr12_integrated.py')
    if sha(runner).upper()!=RUNNER_HASH: raise RuntimeError('Original TRSR12 runner fingerprint mismatch')
    out=a.output_dir.resolve()
    if out.exists(): raise RuntimeError('Use a new output directory')
    protocol=REPO/'experiments/milestone_trsr/TRSR_09_Independent_Test40_20261212_004731/protocol.json'
    ids=json.loads(protocol.read_text(encoding='utf-8'))['test']
    if len(ids)!=40 or len(set(ids))!=40: raise RuntimeError('Test population mismatch')
    mat=a.data_root/'DETRAC-Annos/Test-MAT/DETRAC-Test-Annotations-MAT'
    missing=[s for s in ids if not (mat/f'{s}.mat').is_file() or (mat/f'{s}.mat').stat().st_size==0]
    if missing: raise RuntimeError(f'Missing or empty Test-MAT files: {missing}')
    print('Test-MAT availability: 40/40 PASS',flush=True)
    changes={}; totals={k:0 for k in REPLACEMENTS}
    for name, expected in EXPECTED.items():
        path=(REPO/'scripts/run_exp035'/name).resolve()
        if sha(path).upper()!=expected: raise RuntimeError('Historical source hash mismatch: '+name)
        source=path.read_text(encoding='utf-8-sig')
        counts={k:source.count(k) for k in REPLACEMENTS}
        for k,v in counts.items(): totals[k]+=v
        if any(counts.values()):
            changed=patch_source(source)
            compile(changed,str(path),'exec')
            PATCHED[path]=changed
            changes[name]={'original_sha256':sha(path),'patched_source_sha256':hashlib.sha256(changed.encode()).hexdigest(),'literal_replacements':counts}
            for line in source.splitlines():
                if any(k in line for k in REPLACEMENTS): print(name,':',line.strip(),'->',patch_source(line).strip(),flush=True)
    if not all(totals.values()): raise RuntimeError('Expected literal paths not found; inspect local tracking loader before continuing')
    sys.path.insert(0,str(REPO));sys.path.insert(0,str(runner.parent))
    finder=Finder();sys.meta_path.insert(0,finder)
    try:
        runpy.run_path(str(runner),run_name='__main__')
    finally:
        sys.meta_path.remove(finder)
        if out.is_dir():
            record={'scope':'Test-MAT routing only; post-hoc replay','wrapper_sha256':sha(Path(__file__)),'original_runner_sha256':sha(runner),'changes':changes,'test_mat_root':str(mat),'test_mat_sha256':{s:sha(mat/f'{s}.mat') for s in ids},'historical_sources_unchanged':all(sha(REPO/'scripts/run_exp035'/n).upper()==h for n,h in EXPECTED.items())}
            (out/'testmat_routing.json').write_text(json.dumps(record,indent=2),encoding='utf-8')

if __name__=='__main__': main()
