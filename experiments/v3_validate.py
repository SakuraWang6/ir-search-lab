"""One locked validation run. Use a verified 7B stage, with its costs included."""
import json
import subprocess
import sys
import time

from experiments.clues import rows
from experiments.hop_search import HopSearch
from experiments.citation_hop import CitationHop
from experiments.judge_list import parse
from experiments.v3_fusion import final, fuse
from experiments.v3_rerank import Reranker, candidates
from experiments.v3_select import check, OUT
from experiments.validate_graph import GraphRun
from src.batch import COURSE, POLICY, Trace, write_jsonl
from src.index import ROOT
from src.inference import Generator, read_answer
from training.reranker import REPO, REV

FOLDER = OUT/'dev_locked'


def validate_vote(vote,primary):
    if (vote['candidates']!=primary[:25] or vote['elapsed']<=0 or
        vote['chosen']!=[primary[i] for i in parse(vote['raw'],25)]):
        raise ValueError('7B candidate set or order changed')
    return vote['chosen']


def run(resume=False):
    selected = check()
    data = list(map(json.loads,(ROOT/'output/list_judgments.jsonl').read_text().splitlines()))
    votes = {r['id']:r for r in data}
    questions = rows('dev')
    if len(data)!=50 or set(votes)!={q['id'] for q in questions}:
        raise ValueError('Incomplete 7B run')
    engine = GraphRun('semantic_joint_30')
    hop = HopSearch()
    citation = CitationHop()
    point = Reranker()
    reader = Generator('model')
    info = dict(POLICY, split='dev',method='ir-v3-'+selected,mode='coursework',
                method_type='retrieval',model=';'.join(['BAAI/bge-small-en-v1.5','scikit-learn-1.6.1',
                REPO+'@'+REV,'mlx-community/Qwen2.5-7B-Instruct-4bit','mlx-community/Qwen2.5-1.5B-Instruct-4bit']))
    path = FOLDER/'results.jsonl'
    if resume:
        if json.loads((FOLDER/'run_info.json').read_text())!=info:
            raise ValueError('Configuration mismatch')
        results = list(map(json.loads,path.read_text().splitlines())) if path.exists() else []
        if [r['id'] for r in results]!=[q['id'] for q in questions[:len(results)]]:
            raise ValueError('Incomplete or reordered results')
    else:
        FOLDER.mkdir(exist_ok=False)
        (FOLDER/'traces').mkdir()
        (FOLDER/'run_info.json').write_text(json.dumps(info,indent=2))
        results = []
    for q in questions[len(results):]:
        start = time.monotonic()
        log = Trace(FOLDER,q['id'])
        question = q['question']
        vote = votes[q['id']]
        engine.rank(question,log)
        stage = json.loads(log.path.read_text().splitlines()[-1])
        if stage['tool']!='graph_fusion':
            raise ValueError('Graph stage missing')
        base = stage['output']['doc_ids']
        chosen = validate_vote(vote,stage['output']['primary'])
        t = time.monotonic()
        hop.search(question,base)
        expanded = dict(history=hop.history)
        pool = candidates(base,expanded)
        visited = list(dict.fromkeys(pool+[d for stage_ in hop.history for d in stage_['hits']]))
        log.stage('iterative_search',dict(seeds=base[:10]),expanded,visited,t)
        t = time.monotonic()
        expanded['citations'] = citation.search(question,base)
        log.stage('citation_search',dict(seeds=base[:20]),dict(paths=citation.history),
                  expanded['citations'],t)
        t = time.monotonic()
        scored = point.score(question,pool)
        log.input_tokens += scored['logical_tokens']
        log.stage('qwen3_rerank',dict(model=REPO),scored,pool,t)
        t = time.monotonic()
        if selected=='calibrated':
            from experiments.v3_calibrate import rank
            anchor = rank(json.loads((OUT/'frozen.json').read_text())['calibration'],base,expanded,scored)
        else:
            anchor = fuse(base,expanded,scored,selected)
        docs = final(anchor,chosen)[:10]
        log.input_tokens += vote['input_tokens']
        log.output_tokens += vote['output_tokens']
        log.stage('fixed_list_judge',dict(method=selected,quota=3,candidates=vote['candidates']),
                  dict(raw=vote['raw'],chosen=chosen,doc_ids=docs,input_tokens=vote['input_tokens'],
                       output_tokens=vote['output_tokens'],separate_seconds=vote['elapsed']),docs,t)
        quotes = engine.evidence(question,docs,log)
        answer = read_answer(question,quotes,reader,log)
        elapsed = time.monotonic()-start+vote['elapsed']
        if elapsed>POLICY['limits']['max_seconds']:
            raise TimeoutError(q['id'])
        usage = dict(elapsed_seconds=elapsed,tool_calls=0,tool_calls_complete=True,
                     trace_events=log.count,model_input_tokens=log.input_tokens,
                     model_output_tokens=log.output_tokens,
                     token_notes='Logical unpadded input, including shared Qwen3 prefixes per pair. 7B list stage measured separately, same ordered input. Includes its tokens and wall time.')
        results.append(dict(id=q['id'],doc_ids=docs,evidence=quotes,answer=answer,
                            status='ok' if answer else 'no_answer',usage=usage))
        write_jsonl(path,results)
        print(len(results),round(elapsed,2),flush=True)
    if len(results)!=50:
        raise ValueError('Only evaluate a complete split')
    args = ['--split','dev','--run-dir',str(FOLDER)]
    subprocess.run([sys.executable,str(COURSE/'check_results.py'),*args,'--submission'],check=True)
    subprocess.run([sys.executable,str(COURSE/'evaluate.py'),*args],check=True)
    subprocess.run([sys.executable,'tests/verify_experiments.py',str(FOLDER)],check=True)


if __name__=='__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    run(ap.parse_args().resume)
