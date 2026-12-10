"""Pointwise Qwen3 relevance on a fixed, query-independent candidate budget."""
import json
import re
import time
from urllib.parse import urlsplit

import numpy as np

from experiments.clues import rows
from experiments.v3_oof import OUT
from src.index import CORPUS
from src.sparse import Sparse
from training.reranker import verify

# Follow the yes/no scoring convention of the pinned MLX reranker model card.
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements '
          'based on the Query and the Instruct provided. Note that the answer can '
          'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
          '<Instruct>: Retrieve a web source containing the final answer to this complex question.\n<Query>: ')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def candidates(base,hop):
    pool = dict.fromkeys(base[:100])
    for stage in hop['history']:
        budget = len(pool)+6
        for d in stage['hits']:
            pool[d] = None
            if len(pool)>=budget:
                break
    return list(pool)


class Reranker:
    def __init__(self):
        from mlx_lm import load
        self.model,self.tok = load(str(verify()))
        self.sparse = Sparse()
        self.hosts = {r['doc_id']:urlsplit(r['url']).hostname for r in
                      map(json.loads,(CORPUS/'documents.jsonl').read_text().splitlines())}
        self.ids = [self.tok.convert_tokens_to_ids(w) for w in ('no','yes')]
        self.suffix = self.encode(SUFFIX)

    def encode(self,s):
        return self.tok.encode(s,add_special_tokens=False)

    def inputs(self,q,docs):
        prefix = self.encode(PREFIX+q+'\n<Document>:')
        scores = self.sparse.scores(q)
        sequences = []
        for d in docs:
            text = (CORPUS/'docs'/(d+'.txt')).read_text()
            a,b,_ = self.sparse.windows(scores,d,1)[0]
            match = re.search(r'^title: (.+)$',text[:600],re.M)
            title = match[1][:130] if match else text[:90]
            fragment = ' '.join(text[a:b].split())
            doc = ' '+str(self.hosts[d])+' | '+title+' | '+fragment
            sequences.append(self.encode(doc)[:112]+self.suffix)
        return prefix,sequences

    def logits(self,prefix,sequences,batch=16):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        # Shared query prefix evaluated once, then branched into independent
        # right-padded sequences. Gather each true last position before projection.
        cache = make_prompt_cache(self.model)
        mx.eval(self.model.model(mx.array([prefix]),cache=cache))
        order = sorted(range(len(sequences)),key=lambda i:len(sequences[i]))
        output = np.empty(len(order),dtype=float)
        for start in range(0,len(order),batch):
            indices = order[start:start+batch]
            group = [sequences[i] for i in indices]
            width = len(group[-1])
            inputs = mx.array([s+[0]*(width-len(s)) for s in group])
            copies = make_prompt_cache(self.model)
            for src,dest in zip(cache,copies,strict=True):
                k,v = src.keys_and_values()
                dest.state = mx.repeat(k,len(group),axis=0),mx.repeat(v,len(group),axis=0),len(prefix)
            hidden = self.model.model(inputs,cache=copies)
            last = hidden[mx.arange(len(group)),mx.array([len(s)-1 for s in group])]
            logits = self.model.model.embed_tokens.as_linear(last)[:,self.ids].astype(mx.float32)
            output[indices] = np.asarray(logits[:,1]-logits[:,0])
        if not np.isfinite(output).all():
            raise ValueError('Non-finite relevance')
        return output

    def score(self,question,docs):
        prefix,seq = self.inputs(question,docs)
        values = self.logits(prefix,seq)
        return dict(docs=docs,logits=values.tolist(),prefix=len(prefix),
                    suffix_tokens=sum(map(len,seq)),logical_tokens=len(prefix)*len(docs)+sum(map(len,seq)))


def smoke(model):
    import mlx.core as mx
    prefix = model.encode(PREFIX+'Which planet is known as the Red Planet?\n<Document>:')
    inputs = [model.encode(' '+s)+model.suffix for s in
              ['Mars is called the Red Planet because it looks red.','A bird builds a nest.']]
    actual = model.logits(prefix,inputs)
    reference = []
    for s in inputs:
        no,yes = model.model(mx.array([prefix+s]))[0,-1,model.ids].tolist()
        reference.append(yes-no)
    print('smoke',actual,reference,flush=True)
    if not (actual[0]>actual[1] and np.allclose(actual,reference,atol=.45)):
        raise ValueError('Cached batch differs from standalone prediction')


def train():
    model = Reranker()
    smoke(model)
    base,hop = [json.loads((OUT/f'train_{n}.json').read_text()) for n in ('base','hop')]
    path = OUT/'train_rerank.jsonl'
    done = {r['id']:r for r in map(json.loads,path.open())} if path.exists() else {}
    for n,row in enumerate(rows('train'),1):
        i = row['id']
        pool = candidates(base[i],hop[i])
        if i in done:
            if done[i]['docs']!=pool:
                raise ValueError('Stale ranking')
            continue
        start = time.monotonic()
        result = model.score(row['question'],pool)
        result.update(id=i,seconds=time.monotonic()-start)
        with path.open('a') as f:
            f.write(json.dumps(result)+'\n')
        print(n,round(result['seconds'],2),flush=True)


if __name__=='__main__':
    train()
