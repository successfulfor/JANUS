"""Unmodified pure evaluation functions extracted from the frozen project."""
import numpy as np
from sklearn.metrics import average_precision_score

def retrieval_metrics(labels, scores, window_ids):
    labels = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    if not np.isfinite(scores).all() or not set(labels).issubset({0, 1}):
        raise ValueError("invalid retrieval inputs")
    positives = int(labels.sum())
    if not positives:
        return {"positive_count": 0, "mrr": None, "ap": None,
                **{f"recall_at_{k}": None for k in (1, 5, 10)},
                **{f"hit_at_{k}": None for k in (1, 5, 10)}}
    order = np.lexsort((np.asarray(window_ids, str), -scores))
    ranked = labels[order]
    return {"positive_count": positives,
            "mrr": float(1 / (np.flatnonzero(ranked)[0] + 1)),
            "ap": float(average_precision_score(labels, scores)),
            **{f"recall_at_{k}": float(ranked[:k].sum() / positives) for k in (1, 5, 10)},
            **{f"hit_at_{k}": int(ranked[:k].any()) for k in (1, 5, 10)}}

def bm25_matrix(train_counts, candidate_counts, query_counts, k1=1.5, b=.75):
    """BM25 with train-window-only document frequencies and mean length."""
    n = train_counts.shape[0]
    df = np.asarray((train_counts > 0).sum(axis=0)).ravel()
    mean_length = float(np.asarray(train_counts.sum(axis=1)).mean())
    if n == 0 or mean_length <= 0:
        raise ValueError("empty BM25 training corpus")
    idf = np.log1p((n - df + .5) / (df + .5))
    documents = candidate_counts.astype(float).tocsr(copy=True)
    lengths = np.asarray(documents.sum(axis=1)).ravel()
    for i in range(documents.shape[0]):
        a, z = documents.indptr[i:i + 2]
        tf = documents.data[a:z].copy()
        documents.data[a:z] = (idf[documents.indices[a:z]] * tf * (k1 + 1)
                              / (tf + k1 * (1 - b + b * lengths[i] / mean_length)))
    queries = query_counts.copy()
    queries.data[:] = 1  # Each unique query token contributes once; no qtf boost.
    return (queries @ documents.T).toarray(), {
        "k1": k1, "b": b, "documents": n, "mean_document_length": mean_length,
        "document_frequency": df.tolist(), "idf": idf.tolist()}

def best_f1_threshold(scores,labels):
    scores=np.asarray(scores,dtype=float);labels=np.asarray(labels,dtype=int)
    if scores.shape!=labels.shape or scores.ndim!=1 or not np.isfinite(scores).all() or set(labels)!={0,1}:
        raise ValueError('finite aligned scores and both calibration classes required')
    order=np.argsort(-scores,kind='stable');values=scores[order];truth=labels[order]
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    tp=np.cumsum(truth);positives=int(truth.sum());best_tp=-1;best_denom=1;threshold=None
    for i in ends:
        numerator=int(tp[i]);denominator=positives+int(i)+1
        # Equal rational F1 retains the first (largest) distinct score threshold.
        if numerator*best_denom>best_tp*denominator:
            best_tp,best_denom,threshold=numerator,denominator,float(values[i])
    assert threshold is not None
    return threshold

def binary(scores,labels,threshold):
    y=np.asarray(labels,int);pred=np.asarray(scores,float)>=threshold
    tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum());tn=int(((y==0)&~pred).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)

def flattened(matrix,relations,query_ids,window_ids):
    qi={k:i for i,k in enumerate(query_ids)};wi={k:i for i,k in enumerate(window_ids)}
    assert len({(r['permission_id'],r['window_id']) for r in relations})==len(query_ids)*len(window_ids)==len(relations)
    return np.asarray([matrix[qi[r['permission_id']],wi[r['window_id']]] for r in relations],float)
