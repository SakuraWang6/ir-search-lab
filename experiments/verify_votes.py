"""Combine separately measured retrieval and listwise inference stages on dev.

Check that the judge saw exactly the live primary list, include its elapsed
time and token counts, and recompute evidence. No cached retrieval labels or
answers are used. The output explicitly identifies this as staged inference.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.clues import rows
from experiments.fusion_graph import promote
from experiments.judge_list import parse
from experiments.validate_graph import GraphRun
from src.batch import COURSE, POLICY, Trace, write_jsonl
from src.index import ROOT
from src.inference import Generator,read_answer


def rerank(anchor,vote,primary):
    if vote['candidates'] != primary[:25]:
        raise ValueError('Primary ranking differs from the list scored by the 7B model')
    chosen = [primary[i] for i in parse(vote['raw'],25)]
    if chosen!=vote['chosen'] or vote['elapsed']<=0:
        raise ValueError('Invalid judge output')
    return promote(anchor,chosen,3)[:10]


def run():
    out = ROOT/'output'
    folder = out/'dev_semantic_voted'
    data = list(map(json.loads,(out/'list_judgments.jsonl').read_text().splitlines()))
    votes = {r['id']:r for r in data}
    questions = rows('dev')
    if len(data)!=50 or set(votes)!={q['id'] for q in questions}:
        raise ValueError('Require complete dev judgments')
    engine = GraphRun('semantic_joint_30')
    reader = Generator('model')
    folder.mkdir(exist_ok=False)
    (folder/'traces').mkdir()
    info = dict(POLICY,split='dev',method='ir-graph-semantic-joint-30-vote3-staged',
                mode='coursework',method_type='retrieval',
                model='BAAI/bge-small-en-v1.5;scikit-learn-1.6.1;mlx-community/Qwen2.5-7B-Instruct-4bit;mlx-community/Qwen2.5-1.5B-Instruct-4bit')
    (folder/'run_info.json').write_text(json.dumps(info,indent=2))
    results = []
    for q in questions:
        start = time.monotonic()
        log = Trace(folder,q['id'])
        vote = votes[q['id']]
        engine.rank(q['question'],log)
        stage = json.loads(log.path.read_text().splitlines()[-1])
        if stage['tool']!='graph_fusion':
            raise ValueError('Missing graph ranking')
        primary = stage['output']['primary']
        docs = rerank(stage['output']['doc_ids'],vote,primary)
        log.input_tokens += vote['input_tokens']
        log.output_tokens += vote['output_tokens']
        log.stage('previously_measured_list_judge',dict(candidates=primary[:25],quota=3),
                  dict(raw=vote['raw'],selected=vote['chosen'],doc_ids=docs,
                       input_tokens=vote['input_tokens'],output_tokens=vote['output_tokens'],
                       separately_measured_seconds=vote['elapsed']),docs,time.monotonic())
        quotes = engine.evidence(q['question'],docs,log)
        answer = read_answer(q['question'],quotes,reader,log)
        elapsed = time.monotonic()-start + vote['elapsed']
        if elapsed>POLICY['limits']['max_seconds']:
            raise TimeoutError(q['id'])
        usage = dict(elapsed_seconds=elapsed,tool_calls=0,tool_calls_complete=True,
                     trace_events=log.count,model_input_tokens=log.input_tokens,
                     model_output_tokens=log.output_tokens,
                     token_notes='Staged dev run. Includes separately timed Qwen 7B list inference plus live BGE, ranking and 1.5B answer generation.')
        results.append(dict(id=q['id'],doc_ids=docs,evidence=quotes,answer=answer,
                            status='ok' if answer else 'no_answer',usage=usage))
        write_jsonl(folder/'results.jsonl',results)
        if len(results)%10==0:
            print(len(results),flush=True)
    args = ['--split','dev','--run-dir',str(folder)]
    subprocess.run([sys.executable,str(COURSE/'check_results.py'),*args,'--submission'],check=True)
    subprocess.run([sys.executable,str(COURSE/'evaluate.py'),*args],check=True)
    subprocess.run([sys.executable,'tests/verify_experiments.py',str(folder)],check=True)


if __name__ == '__main__':
    run()
