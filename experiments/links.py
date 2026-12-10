"""Corpus-only graph: cosine similarity on rare, non-numeric words."""
from array import array
import sqlite3
import numpy as np
from scipy.sparse import csc_matrix
from sklearn.preprocessing import normalize

from src.index import INDEX, ROOT

GRAPH = ROOT/'.local/rare_neighbors.npz'


def build(k=64):
    db = sqlite3.connect(INDEX.as_uri()+'?mode=ro', uri=True)
    docs = [r[0] for r in db.execute('SELECT id FROM docs ORDER BY i')]
    offsets, pairs = array('i', [0]), array('I')
    for word, data in db.execute('SELECT word,postings FROM terms WHERE length(postings) BETWEEN 16 AND 960'):
        if len(word) >= 4 and word.isalpha():
            pairs.frombytes(data)
            offsets.append(len(pairs)//2)
    db.close()
    idx, tf = np.asarray(pairs).reshape(-1,2).T
    weights = (1 + np.log(tf)) * np.repeat(np.log(len(docs)/np.diff(offsets)), np.diff(offsets))
    x = normalize(csc_matrix((weights.astype('f'),idx,offsets), shape=(len(docs),len(offsets)-1)).tocsr())
    adj = x @ x.T
    adj.setdiag(0)
    adj.eliminate_zeros()
    links = np.zeros((len(docs),k),dtype='i')
    sim = np.zeros_like(links,dtype='f')
    for i,(a,b) in enumerate(zip(adj.indptr,adj.indptr[1:])):
        best = a + np.argsort(-adj.data[a:b])[:k]
        links[i,:len(best)] = adj.indices[best]
        sim[i,:len(best)] = adj.data[best]
    np.savez(GRAPH, docs=docs, links=links, sim=sim)
    print(x.shape, adj.nnz, sim[:,0].mean())


if __name__ == '__main__':
    build()
