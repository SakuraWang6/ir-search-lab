"""Create a separate internal development bundle, never modify the frozen submission."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.freeze import ROOT, OUT, sources

RUNS = ['dev_bridge_gold','dev_fusion_pair_30','dev_semantic_reader','dev_semantic_voted']
ARTIFACTS = ['bridge','balanced','context_rank','stack_support','semantic_links']
STATS = ['p3_diagnosis','graph_diagnosis','entity_rank','entity_genre','entity_walk',
         'entity_tune','learn_rank','fusion_graph','semantic_fusion','policy_recovery',
         'one_search_comparison','positive_search_comparison','consensus_policy',
         'cross_check','fusion_judged','semantic_judged','optimization_summary']
FITS = ['one_search_fit','positive_search_fit']


def collect():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise ValueError('Commit the code before packaging')
    if sources()!=json.loads((OUT/'frozen.json').read_text())['code_sha256']:
        raise ValueError('The original P3 source files changed')
    files = []
    for name in subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines():
        if name.startswith(('src/','experiments/','training/','tests/')) or name in (
                'run.sh','prepare.py','README.md','EXPERIMENTS.md','GRAPH_REPRO.md','RESULTS.md'):
            files.append(ROOT/name)
    for a in ARTIFACTS:
        files.append(OUT/(a+'.joblib'))
    files.extend(OUT/(s+'.json') for s in STATS+ARTIFACTS)
    files.append(OUT/'list_judgments.jsonl')
    for fit in FITS:
        folder = OUT/fit
        files.extend([folder/'summary.json',folder/'masks.json',folder/'adapter/adapter_config.json',
                      folder/'adapter/adapters.safetensors',OUT/fit.replace('_fit','_data')/'summary.json'])
        files.extend(folder.glob('epoch_*/steps.json'))
        if sha256((folder/'adapter/adapters.safetensors').read_bytes()).hexdigest()!=json.loads(
                (folder/'summary.json').read_text())['sha256']:
            raise ValueError('Adapter digest mismatch')
    for run in RUNS:
        folder = OUT/run
        if json.loads((folder/'run_info.json').read_text())['split']!='dev':
            raise ValueError('Dev only')
        traces = list((folder/'traces').glob('*.jsonl'))
        if len(traces)!=50 or len((folder/'results.jsonl').read_text().splitlines())!=50:
            raise ValueError('Incomplete dev run')
        files.extend(traces)
        files.extend(folder/name for name in ['run_info.json','results.jsonl','per_query.csv','metrics.json'])
    return files


def package():
    files = collect()
    dest = OUT/'IR_graph_dev.zip'
    manifest = {}
    with ZipFile(dest.with_suffix('.partial'),'w',compression=ZIP_DEFLATED) as z:
        for src in sorted(files):
            name = str(src.relative_to(ROOT))
            if name in manifest:
                raise ValueError(f'Duplicate: {name}')
            content = src.read_bytes()
            z.writestr(name,content)
            manifest[name] = sha256(content).hexdigest()
        z.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with ZipFile(dest.with_suffix('.partial')) as z:
        assert z.testzip() is None
        for name,digest in manifest.items():
            assert sha256(z.read(name)).hexdigest()==digest
    dest.with_suffix('.partial').replace(dest)
    print(dest,dest.stat().st_size,len(manifest))


if __name__ == '__main__':
    package()
