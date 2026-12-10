"""Recompute the selected graph run directly from questions and the corpus.

No stored query features, previous predictions or labels are used at inference.
The course evaluator runs as a separate process after all results are written.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.clues import ClueIndex, parts, rows
from experiments.entity_rank import EntityRank
from experiments.entity_walk import EntityWalk
from src.batch import COURSE, POLICY, Trace, write_jsonl
from src.index import ROOT
from src.inference import Generator, read_answer


class GraphRun:
    def __init__(self, method):
        self.index = ClueIndex()
        self.method = method
        if method == 'walk':
            self.entity = EntityRank()
            self.walk = EntityWalk(self.entity)
        else:
            import joblib
            if method.startswith('context_'):
                from experiments.context_rank import Context, score
                self.f = Context()
                self.scorer = score
                self.models = joblib.load(ROOT/'output/context_rank.joblib')
            else:
                from experiments.bridge import Bridge, scores
                self.f = Bridge()
                self.scorer = lambda models,r: scores(models,[r])
                self.models, _ = joblib.load(ROOT/'output/bridge.joblib')
            self.entity = self.f.entities
            self.key = method.split('_',1)[1]
        self.docs = np.array(self.entity.docs)
        if self.entity.docs != self.index.sparse.docs:
            raise ValueError('Corpus order mismatch')

    def rank(self, query, log):
        start = time.monotonic()
        x,tokens = self.index.retrieve(query)
        log.input_tokens += tokens
        entity = self.entity.features(query)
        for name,values in [('passage',entity[0]),('clue',entity[1]),('dense',x[:,12]),('title_support',entity[3])]:
            idx = np.argsort(-values,kind='stable')[:100]
            ids = self.docs[idx].tolist()
            log.stage(name,{'parts':parts(query)},dict(doc_ids=ids,scores=values[idx].tolist()),ids,start)
            start = time.monotonic()
        if self.method == 'walk':
            values = self.walk.features(x,entity)[5]
            pool = np.arange(len(values))
        else:
            r = (None,*self.f.transform(x,entity))
            pool = r[2]
            values = self.scorer(self.models,r)[self.key]
        idx = np.argsort(-values,kind='stable')[:100]
        ids = self.docs[pool[idx]].tolist()
        log.stage('graph_ranking',dict(method=self.method,pool=len(pool)),
                  dict(doc_ids=ids,scores=values[idx].tolist()),ids,start)
        return ids[:10]

    def evidence(self,query,docs,log):
        start = time.monotonic()
        sparse = self.index.sparse
        scores = sparse.scores(query)
        quotes = []
        spans = []
        for d in docs:
            a,b,_ = sparse.windows(scores,d,1)[0]
            excerpt = log.text(d)[a:b]
            if len(excerpt)>=20:
                quotes.append(dict(doc_id=d,text=excerpt))
                spans.append(dict(doc_id=d,start=a,text=excerpt))
            if len(quotes)==5:
                break
        log.stage('evidence',dict(limit=5),dict(spans=spans),[s['doc_id'] for s in spans],start)
        return quotes


def run(method,folder,reader):
    engine = GraphRun(method)
    model = Generator('model') if reader else None
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'traces').mkdir()
    models = ['BAAI/bge-small-en-v1.5']
    if method != 'walk':
        models.append('scikit-learn-1.6.1/'+method)
    if reader:
        models.append('mlx-community/Qwen2.5-1.5B-Instruct-4bit')
    info = dict(POLICY,split='dev',method='ir-graph-'+method,mode='coursework',
                method_type='retrieval',model=';'.join(models))
    (folder/'run_info.json').write_text(json.dumps(info,indent=2))
    results = []
    for row in rows('dev'):
        start = time.monotonic()
        log = Trace(folder,row['id'])
        query = row['question']
        docs = engine.rank(query,log)
        quotes = engine.evidence(query,docs,log)
        answer = read_answer(query,quotes,model,log) if model else ''
        elapsed = time.monotonic()-start
        if elapsed>POLICY['limits']['max_seconds']:
            raise TimeoutError(row['id'])
        usage = dict(elapsed_seconds=elapsed,tool_calls=0,tool_calls_complete=True,
                     trace_events=log.count,model_input_tokens=log.input_tokens,
                     model_output_tokens=log.output_tokens,token_notes='Unpadded online BGE and optional reader tokens')
        results.append(dict(id=row['id'],doc_ids=docs,evidence=quotes,answer=answer,
                            status='ok' if answer else 'no_answer',usage=usage))
        write_jsonl(folder/'results.jsonl',results)
        if len(results)%10 == 0:
            print(len(results),flush=True)
    args = ['--split','dev','--run-dir',str(folder)]
    subprocess.run([sys.executable,str(COURSE/'check_results.py'),*args,'--submission'],check=True)
    subprocess.run([sys.executable,str(COURSE/'evaluate.py'),*args],check=True)
    subprocess.run([sys.executable,'tests/verify_experiments.py',str(folder)],check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('method')
    ap.add_argument('output',type=Path)
    ap.add_argument('--reader',action='store_true')
    args = ap.parse_args()
    run(args.method,args.output,args.reader)
