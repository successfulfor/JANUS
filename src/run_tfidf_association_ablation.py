"""Classical lexical association replacement; existing neural baseline retained."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import run_best_component_ablation as cache
import run_three_module_ablation as downstream
from train_association import rows,static_tokens,event_tokens
from calibrate_association import cutoff,evaluate

native=cache.native;ROOT=native.ROOT
OUT=ROOT/'results/full_experiment/tfidf_association_ablation_v1'
DATA=ROOT/'data/tfidf_association_ablation_v1'


def cap_text(cap):return ' '.join(static_tokens(cap))
def episode_text(events):return ' '.join(token for event in events for token in event_tokens(event))


class LexicalAssociation:
    def __init__(self,vectorizer,threshold):
        self.vectorizer=vectorizer;self.cutoff=float(threshold);self.card_cache={}

    def score(self,cards,prefix):
        texts=tuple(cap_text(card['capability']) for card in cards)
        if texts not in self.card_cache:self.card_cache[texts]=self.vectorizer.transform(texts)
        event=self.vectorizer.transform([episode_text(prefix)])
        q=(self.card_cache[texts]@event.T).toarray().ravel().astype(np.float32)
        q=np.clip(q,0,1)
        return np.where((q>=self.cutoff)&(q>0),q,0).astype(np.float32)


def fit():
    if OUT.exists():raise ValueError('refusing existing classical baseline')
    OUT.mkdir()
    old=ROOT/'results/full_experiment/association_prefix_observed_actor_v1'
    source=ROOT/json.loads((old/'training_contract.json').read_text())['arguments']['pair_dir']
    caps=list(rows(source/'capabilities.jsonl'));eps=list(rows(source/'episodes.jsonl'))
    train_text=[cap_text(c) for c in caps if c['split']=='train']+[episode_text(e['sysdig_support']) for e in eps if e['split']=='train']
    vectorizer=TfidfVectorizer(lowercase=True,token_pattern=r'(?u)\b[a-z][a-z0-9_]*\b',norm='l2')
    vectorizer.fit(train_text)
    cs={c['capability_id']:c for c in caps if c['split']=='val'}
    es={e['episode_id']:e for e in eps if e['split']=='val'}
    pairs=[p for p in rows(source/'pairs.jsonl') if p['capability_id'] in cs and p['episode_id'] in es]
    cm=vectorizer.transform([cap_text(c) for c in cs.values()]);em=vectorizer.transform([episode_text(e['sysdig_support']) for e in es.values()])
    ci={k:i for i,k in enumerate(cs)};ei={k:i for i,k in enumerate(es)}
    matrix=(cm@em.T).toarray()
    scores=np.array([matrix[ci[p['capability_id']],ei[p['episode_id']]] for p in pairs]);labels=np.array([p['label'] for p in pairs])
    threshold=cutoff(scores,labels)
    joblib.dump({'vectorizer':vectorizer,'cutoff':threshold},OUT/'tfidf.joblib')
    native.dump(OUT/'protocol.json',{'association':'unigram TF-IDF cosine, vocabulary/IDF fit train texts only, no pair-loss optimization',
        'cutoff':threshold,'association_validation':evaluate(scores,labels,threshold),
        'labels':'permission-use validation only; no attack labels or detection-test tuning',
        'source_hashes':{f:native.digest(source/f) for f in ('capabilities.jsonl','episodes.jsonl','pairs.jsonl')},
        'B':'same retained best B seed42/10epochs/gate/max/CLONE, same graph/GT/splits',
        'uniform_attention':'1/prefix_length; same resource observability gate',
        'q_semantics':'raw cosine with rejection, not probability; evidence scale differs, report distribution',
        'permission_vector':'same old graph embedding z for B input, not used to score association',
        'not_a_replacement_of_old_result':True,'test_read':False})
    print(json.dumps({'phase':'tfidf_fitted','validation':evaluate(scores,labels,threshold)}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('fit','prepare','train','evaluate'));args=p.parse_args()
    native.torch.set_num_threads(1)
    if args.phase=='fit':fit();return
    cache.configure();cache.OUT=OUT;cache.DATA=DATA;cache.common.OUT=OUT;cache.common.DATA=DATA
    if args.phase=='prepare':
        state=joblib.load(OUT/'tfidf.joblib')
        cache.prepare('global_association',sparse=True,lexical_model=LexicalAssociation(state['vectorizer'],state['cutoff']))
    else:
        import sys
        downstream.OUT=OUT;downstream.DATA=DATA
        sys.argv=[sys.argv[0],args.phase,'global_association'];downstream.main()
        if args.phase=='evaluate':
            classical=json.loads((OUT/'global_association_clone.json').read_text())['causal_clone']
            originals=json.loads((ROOT/'results/full_experiment/three_module_ablation_v1/comparison.json').read_text())['variants']
            native.dump(OUT/'comparison.json',{'variants':{**originals,'tfidf_association':classical},
                'original_global_result_preserved':True,'test_based_parameter_selection':False})


if __name__=='__main__':main()
