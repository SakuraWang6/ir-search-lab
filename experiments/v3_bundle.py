"""A local development bundle, with no held-out test data or base models."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.v3_select import check, OUT, ROOT


def files():
    method = check()
    report = json.loads((OUT/'audit.json').read_text())
    if report['selected']!=method or sum(report['paired'].values())!=50:
        raise ValueError('Need an audited validation result')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise ValueError('Commit source changes first')
    paths = [ROOT/p for p in subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
             if p.startswith(('experiments/','training/','src/','tests/')) or p in (
                 'GRAPH_REPRO.md','V3_REPRO.md','README.md','EXPERIMENTS.md','RESULTS.md','prepare.py','run.sh')]
    paths.extend([ROOT/'output'/p for p in ('bridge.joblib','semantic_links.joblib','list_judgments.jsonl',
                                           'dev_semantic_voted/metrics.json','dev_semantic_voted/results.jsonl')])
    paths.append(ROOT/'.local/citation_links_v2.json')
    paths.extend(OUT/p for p in ('audit.json','frozen.json','frozen.sha256','folds.json','train_base.json',
                                  'train_citation.json','train_citation_trace.json','train_hop.json','train_rerank.jsonl'))
    dev = OUT/'dev_locked'
    traces = sorted((dev/'traces').glob('*.jsonl'))
    if len(traces)!=50:
        raise ValueError('Missing traces')
    paths.extend(traces)
    paths.extend(dev/p for p in ('metrics.json','per_query.csv','results.jsonl','run_info.json'))
    return paths


def main():
    paths = files()
    dest = OUT/'IR_v3_dev.zip'
    temp = dest.with_suffix('.partial')
    manifest = {}
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as z:
        for path in sorted(paths):
            name = str(path.relative_to(ROOT))
            if name in manifest:
                raise ValueError(name)
            data = path.read_bytes()
            z.writestr(name,data)
            manifest[name] = sha256(data).hexdigest()
        z.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with ZipFile(temp) as z:
        if z.testzip() or any(sha256(z.read(n)).hexdigest()!=h for n,h in manifest.items()):
            raise ValueError('Corrupt archive')
    temp.replace(dest)
    print(dest,len(paths),dest.stat().st_size)


if __name__=='__main__':
    main()
