"""Query-balanced listwise calibration on precomputed train-only OOF rankings.

Weights, in order, are graph rank, standardized Qwen logit gap and two
successive bridge ranks. All four weights must be nonnegative. The small ridge
penalty shrinks toward the unmodified graph. No document or question IDs enter
the feature matrix. The caller owns label access and checkpoint serialization.

The folds are for comparing calibrators on the existing cross-fitted graph
features. They are not a nested estimate of the entire feature pipeline.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

PRIOR = np.array([1., 0., 0., 0.])
RIDGE = 0.1


def _rank_signal(docs, ordered):
    if len(set(ordered)) != len(ordered):
        raise ValueError('Duplicate document in retrieval list')
    # An unseen document ties just below the end of the corresponding list.
    n = len(ordered)+1
    strength = {doc: np.log(n/pos) for pos, doc in enumerate(ordered, 1)}
    return np.array([strength.get(doc, 0.) for doc in docs])


def features(base, hop, point):
    docs = point['docs']
    gap = np.asarray(point['logits'], dtype=float)
    if (not docs or len(set(docs)) != len(docs) or not set(base).issubset(docs)
            or gap.shape != (len(docs),) or not np.isfinite(gap).all()):
        raise ValueError('Mismatched or non-finite reranker inputs')
    z = np.clip((gap-gap.mean())/max(1., float(gap.std())), -3., 3.)
    hops = [s['hits'] for s in hop['history'][:2]]
    hops.extend([[]] * (2-len(hops)))
    return np.column_stack([_rank_signal(docs, base), z,
                            *(_rank_signal(docs, h) for h in hops)])


def _target(docs, label):
    positive = np.isin(docs, label['gold_doc_ids'])
    evidence = np.isin(docs, label['evidence_doc_ids']) & ~positive
    # Never force a question with no answer candidate to treat a distractor
    # or supporting source as the final answer document.
    if not positive.any():
        return None
    target = positive / positive.sum()
    if evidence.any():
        target = .85 * target + .15 * evidence / evidence.sum()
    return target


def fit(train_ids, base, hop, point, truth):
    """Return four JSON-safe weights, accessing only the requested questions."""
    ids = list(train_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Expected unique, nonempty training IDs')
    examples = []
    for q in ids:
        x = features(base[q], hop[q], point[q])
        target = _target(point[q]['docs'], truth[q])
        if target is not None:
            examples.append((x, target))
    if not examples:
        return PRIOR.tolist()

    def objective(w):
        loss = 0.
        grad = np.zeros_like(w)
        for x, target in examples:
            logits = x @ w
            norm = logsumexp(logits)
            loss += norm - target @ logits
            grad += x.T @ (np.exp(logits - norm) - target)
        diff = w - PRIOR
        return (loss / len(examples) + RIDGE * (diff @ diff) / 2,
                grad / len(examples) + RIDGE * diff)

    result = minimize(objective, PRIOR, jac=True, bounds=[(0., None)] * 4,
                      method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x.tolist()


def rank(model, base_list, hop_record, point_record):
    """Use only online signals, breaking equal scores in candidate input order."""
    w = np.asarray(model, dtype=float)
    if w.shape != (4,) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Expected four finite nonnegative coefficients')
    scores = features(base_list, hop_record, point_record) @ w
    return [point_record['docs'][i] for i in np.argsort(-scores, kind='stable')]


def crossfit(folds, base, hop, point, truth):
    """Return (out-of-fold predictions, full train coefficients)."""
    keys = set(base)
    if not keys or any(set(d) != keys for d in (hop, point, truth)):
        raise ValueError('Training tables disagree')
    held = [q for fold in folds for q in fold['heldout']]
    if len(held) != len(keys) or set(held) != keys:
        raise ValueError('Each training question must be held out once')
    predictions = {}
    for fold in folds:
        train_ids = fold['fit']
        if not fold['heldout'] or set(train_ids) != keys - set(fold['heldout']):
            raise ValueError('Overlapping or incomplete partition')
        coeffs = fit(train_ids, base, hop, point, {q: truth[q] for q in train_ids})
        for q in fold['heldout']:
            predictions[q] = rank(coeffs, base[q], hop[q], point[q])
    return predictions, fit(sorted(keys), base, hop, point, truth)
