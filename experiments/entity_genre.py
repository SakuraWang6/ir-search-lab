"""One-hop graph with question-dependent genre and date matching."""
from collections import Counter, defaultdict
from itertools import product
import json
import re

import numpy as np

from experiments.entity_rank import EntityRank, records, evaluate, relative, top_ten
from experiments.entity_tune import load, TunedEntity
from src.index import CORPUS, ROOT, tokenize


GENRES = (
    "paper journal doi abstract study research article pubmed researchgate citations scientific experiment review proceedings",
    "faculty thesis university graduate dissertation college school degree supervisor doctoral professor masters academic",
    "income company fiscal expenses revenue financial investors operating shares shareholder annual earnings profit sales",
    "movie film series director character screen episode television cast actor actress screenplay starring imdb drama comedy",
    "game games video steam platform console player gameplay developer nintendo playstation xbox",
    "music song songs album albums band musical singer musicians songwriter lyrics track concert released jazz recording",
    "author writer published book books novel story fiction publisher writing isbn chapter poetry read stories",
    "born died birth family child children married father mother parents spouse siblings marriage death biography",
    "athlete football soccer rugby tennis season goal goals team played league coach match player games competition championship",
    "city population town county buildings building monument located river museum built street historic founded village state",
    "military war army general battle service served commander forces officer regiment",
    "artist painting painter arts exhibition museum gallery sculpture work design architecture art",
    "blog posted comments comment post blogger wordpress posts read",
    "published newspaper magazine interview news editor journalist article report",
)
TOPICS = [set(words.split()) for words in GENRES]
STOP = set("this what when have from that with name which there were their about published they more first into before between been where these after other person also known time would country could same years year".split())
YEAR = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")


def topics(tokens):
    counts = Counter(tokens)
    return np.log1p([sum(counts[w] for w in words) for words in TOPICS])


def phrases(tokens):
    return set((a,b) for a,b in zip(tokens,tokens[1:]) if len(a)>2 and len(b)>2 and a not in STOP and b not in STOP)


class Genre:
    def __init__(self):
        self.phrases = defaultdict(list)
        self.years = defaultdict(list)
        self.genre = []
        self.length = []
        for i,row in enumerate(records(CORPUS/"documents.jsonl")):
            with (CORPUS/row["path"]).open() as f:
                text = f.read(3000)
            words = tokenize(text)
            for pair in phrases(words):
                self.phrases[pair].append(i)
            for year in set(YEAR.findall(text)):
                self.years[year].append(i)
            self.genre.append(topics(words))
            self.length.append(row["chars"])
        z = np.stack(self.genre)
        self.genre = z / np.maximum(np.linalg.norm(z,axis=1,keepdims=True), 1.)
        self.long = np.clip(np.log(np.array(self.length)/10000),0,3)

    def features(self, q):
        terms = tokenize(q)
        distribution = topics(terms)
        affinity = relative(np.sum(self.genre*distribution, axis=1))
        extra = np.zeros(len(self.long))
        for pair in sorted(phrases(terms)):
            idx = self.phrases.get(pair)
            if idx:
                extra[idx] += np.log(10001/len(idx))
        date = np.zeros(len(self.long))
        for year in sorted(set(YEAR.findall(q))):
            idx = self.years.get(year)
            if idx:
                date[idx] += np.log(10001/len(idx))
        scholarly = max(distribution[:3]) / max(1.,distribution.max())
        return np.stack([affinity, relative(extra), relative(date), self.long*scholarly])


def run():
    rank = EntityRank()
    model = Genre()
    tuned = TunedEntity(rank)
    walk = tuned.walk
    docs = np.asarray(rank.docs)
    results = {}
    for split in ("train","dev"):
        rows,x,entity = load(rank,split)
        base = np.stack([walk.features(a,b)[5] for a,b in zip(x,entity,strict=True)])
        seed, prior, forward, backward = tuned.seeds(x,entity,.5,.21,.08)
        support = forward+2*backward
        calibrated = (seed + .35*seed.max(axis=1,keepdims=True)*support /
                      np.maximum(support.max(axis=1,keepdims=True),1e-8)) * prior
        alternatives = (base, calibrated, np.sqrt(base*calibrated))
        fields = np.stack([model.features(q["question"]) for q in rows], axis=1)
        if split=="train":
            grid = product(range(3), (0,.25,.5,.85),(0,.15,.4),(0,.12,.25),(0,.1,.2))
        else:
            grid = [results["train"]["config"]]
        table = []
        truth = records(CORPUS.parent/"datas/train_labels.jsonl") if split=="train" else None
        for config in grid:
            bonus = sum(w*f for w,f in zip(config[1:], fields, strict=True))
            scores = alternatives[config[0]] * np.exp(bonus)
            predictions = {q["id"]: docs[top_ten(s)].tolist() for q,s in zip(rows,scores,strict=True)}
            if truth is None:
                truth = records(CORPUS.parent/"datas/dev_labels.jsonl")
            hits,recall = evaluate(predictions, truth)
            table.append(dict(hits=hits, recall=recall, config=config))
        results[split] = max(table, key=lambda a:(a["hits"],a["recall"]))
        print(split,results[split], flush=True)
        if split=="train":
            results["grid"] = table
    results["predictions"] = predictions
    (ROOT/"output/entity_genre.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    run()
