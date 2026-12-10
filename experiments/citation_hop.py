"""Exact corpus links for multihop retrieval, evaluated with train-only OOF seeds.

No network requests are made. Alias matching is contiguous and token-bounded.
Rare words anchor contiguous phrase matches in the corpus.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import re
import sqlite3
from urllib.parse import unquote, urlsplit

import numpy as np

from src.index import ROOT, CORPUS, INDEX, fingerprint, tokenize
from src.sparse import Sparse


CACHE = ROOT/'.local/citation_links_v2.json'
LONG_ID = re.compile(r'(?<![a-z0-9])(?:[a-z]{0,5}\d{7,}[a-z]?)(?![a-z0-9])')
DOI = re.compile(r'10\.\d{4,9}/[-._;()/:a-z0-9]+')
NAME = re.compile(r'\b[A-Z][a-z]{2,}(?:[ \t]+(?:[A-Z]\.|[A-Z][a-z]{2,})){1,3}\b')
FIELD = re.compile(r'^(title|author): (.+)$',re.M)


def keys(row, text):
    url = unquote(row['url']).lower()
    path = urlsplit(url).path
    meta = dict(FIELD.findall(text[:700]))
    title = meta.get('title','')
    yield 'title',title
    for part in re.split(r'\s+[-–—|:]\s+|:\s+|\s+\(',title):
        yield 'alias',part
    for field in [title,meta.get('author',''),text[:350]]:
        for name in NAME.findall(field):
            yield 'name',name
    slug = re.sub(r'\.[a-z]{2,5}$','',path.rstrip('/').split('/')[-1])
    yield 'slug',slug
    for number in LONG_ID.findall(url):
        yield 'id',number
    for doi in DOI.findall(url):
        yield 'doi',doi.rstrip('.,)')


def canonical(text):
    return ' '.join(tokenize(text))


def build():
    corpus = list(map(json.loads,(CORPUS/'documents.jsonl').read_text().splitlines()))
    docs = [r['doc_id'] for r in corpus]
    db = sqlite3.connect(INDEX.as_uri()+'?mode=ro',uri=True)
    if [r[0] for r in db.execute('SELECT id FROM docs ORDER BY i')] != docs:
        raise ValueError('Rebuild full document index')
    @lru_cache(maxsize=80000)
    def df(token):
        r = db.execute('SELECT length(postings) FROM terms WHERE word=?',(token,)).fetchone()
        return r[0]//8 if r else 0
    aliases = defaultdict(dict)
    weights = dict(title=1.,alias=.85,name=.7,slug=.8,id=1.5,doi=2.)
    for i,row in enumerate(corpus):
        with (CORPUS/row['path']).open() as f:
            text = f.read(700)
        for typ,raw in keys(row,text):
            norm = canonical(raw)
            words = norm.split()
            if typ not in ('doi','id'):
                if not 2<=len(words)<=40 or len(norm)<8 or sum(w.isalpha() for w in words)<2:
                    continue
            previous = aliases[norm].get(i)
            if not previous or weights[typ]>weights[previous]:
                aliases[norm][i] = typ
    # Check each potential alias only at occurrences of its rarest word.
    anchors = defaultdict(list)
    found = defaultdict(set)
    for phrase,targets in sorted(aliases.items()):
        if len(targets)>8:
            continue
        words = phrase.split()
        rare = min(words,key=df)
        if 1<=df(rare)<=350:
            anchors[rare].append((words.index(rare),words,phrase))
        if len(targets)>1:
            found[phrase].update(targets)
    db.close()
    for i,row in enumerate(corpus):
        tokens = tokenize((CORPUS/row['path']).read_text())
        for k,w in enumerate(tokens):
            if w not in anchors:
                continue
            for offset,words,phrase in anchors[w]:
                a = k-offset
                if a>=0 and tokens[a:a+len(words)]==words and i not in aliases[phrase]:
                    found[phrase].add(i)
    connections = defaultdict(dict)
    for phrase,mentions in sorted(found.items()):
        targets = aliases[phrase]
        n = len(mentions|targets.keys())
        if n>45:
            continue
        for i in sorted(mentions):
            for j,kind in targets.items():
                if i==j:
                    continue
                length = len(phrase.split())
                strength = weights[kind]*(1+min(5,length-2)*.15)/math.sqrt(n-1)
                for u,v,scale in ((i,j,1.),(j,i,.85)):
                    item = connections[docs[u]].get(docs[v])
                    if item is None or strength*scale>item[0]:
                        connections[docs[u]][docs[v]] = [round(strength*scale,6),kind,phrase,docs[i]]
    record = {'signature':fingerprint(),'neighbors':connections}
    import os
    temp = CACHE.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(record))
    temp.replace(CACHE)
    return record


class CitationHop:
    def __init__(self):
        cache = json.loads(CACHE.read_text()) if CACHE.exists() else build()
        if cache['signature']!=fingerprint():
            raise ValueError('Rebuild citation links')
        self.neighbors = cache['neighbors']
        self.sparse = Sparse()
        self.docs = self.sparse.docs
        self.index = {d:i for i,d in enumerate(self.docs)}
        self.history = []

    def search(self,question,seed_ids):
        seeds = list(dict.fromkeys(seed_ids))
        if not set(seeds).issubset(self.index):
            raise ValueError('Unknown seed')
        score = np.maximum.reduceat(self.sparse.scores(question),self.sparse.first)
        score /= max(1e-8,float(score.max()))
        support = Counter()
        paths = defaultdict(list)
        for pos,doc in enumerate(seeds[:20]):
            links = self.neighbors.get(doc,{})
            for d,(weight,kind,phrase,source) in links.items():
                contribution = weight/(1+.13*pos)/(1+len(links)/15)**.5
                support[d] += contribution
                paths[d].append(dict(seed=doc,kind=kind,phrase=phrase,mention_source=source,
                                     weight=contribution))
        self.scores = {d:v*(.35+float(score[self.index[d]])) for d,v in support.items()}
        ranking = sorted(support,key=lambda d:(-self.scores[d],d))[:100]
        self.history = [dict(doc_id=d,score=self.scores[d],links=paths[d]) for d in ranking]
        return ranking


def evaluate(base, proposals, truth):
    metrics = Counter()
    for i,docs in proposals.items():
        gold = set(truth[i]['gold_doc_ids'])
        other = set(truth[i]['evidence_doc_ids'])
        for k in (10,100):
            original = set(base[i][:k])
            promoted = set(docs[:k])
            before = bool(original & gold)
            after = bool(promoted & gold)
            metrics[f'hit{k}'] += after
            metrics[f'gained{k}'] += after and not before
            metrics[f'lost{k}'] += before and not after
            metrics[f'union{k}'] += bool((original|promoted) & gold)
            metrics[f'evidence{k}'] += len(promoted & other)/len(other)/len(truth)
    return dict(metrics)


def train():
    folder = ROOT/'output/v3'
    data = ROOT/'.local/course/datas'
    base = json.loads((folder/'train_base.json').read_text())
    hop = json.loads((folder/'train_hop.json').read_text())
    questions = {r['id']:r['question'] for r in map(json.loads,(data/'train.jsonl').read_text().splitlines())}
    if not (len(base)==100 and base.keys()==hop.keys()==questions.keys()):
        raise ValueError('Expected 100 OOF training anchors')
    engine = CitationHop()
    records = {}
    for tag,seeds in [('base',base),('hop',{i:r['docs'] for i,r in hop.items()})]:
        runs = {}
        for qid,query in questions.items():
            engine.search(query,seeds[qid])
            runs[qid] = engine.history
        records[tag] = runs
    (folder/'train_citation_trace.json').write_text(json.dumps(records))
    truth = {r['id']:r for r in map(json.loads,(data/'train_labels.jsonl').read_text().splitlines())}
    if truth.keys()!=questions.keys():
        raise ValueError('Incomplete training evaluation')
    summary = {'base':evaluate(base,base,truth)}
    for tag,run in records.items():
        citations = {i:[x['doc_id'] for x in docs] for i,docs in run.items()}
        summary[f'{tag}_links'] = evaluate(base,citations,truth)
        for quota in (1,2,3):
            predictions = {i:list(dict.fromkeys(v[:10-quota]+citations[i][:quota]+v+citations[i]))
                           for i,v in base.items()}
            summary[f'{tag}_quota{quota}'] = evaluate(base,predictions,truth)
    # Additional exploratory checks are separate from protected-prefix options.
    for w in (.25,.5,1.):
        prediction = {}
        for i,seeds in base.items():
            votes = {d:1/(rank+10) for rank,d in enumerate(seeds,1)}
            for rank,item in enumerate(records['base'][i],1):
                d = item['doc_id']
                votes[d] = votes.get(d,0)+w/(rank+10)
            prediction[i] = sorted(votes,key=lambda d:-votes[d])[:100]
        summary[f'base_rrf_{w}'] = evaluate(base,prediction,truth)
    (folder/'train_citation.json').write_text(json.dumps(summary,indent=2))
    for name,m in summary.items():
        print(name,m)


if __name__=='__main__':
    train()
