"""Reproducible verification, independent synthetic boards and five-card census."""
from collections import Counter
import itertools,json
from pathlib import Path
from poker import dataset
from custom_nodes.poker_vision import engine as e

if __name__=='__main__':
    counts=[0]*9
    for five in itertools.combinations(e.DECK,5):
        counts[e.rank(e.mask_of(five))//e.UNIT]+=1
    assert counts==[1302540,1098240,123552,54912,10200,5108,3744,624,40]
    rows=dataset(400,seed=713)
    labels=['flop','turn','river','review']
    matrix={k:dict(Counter(r['route'] for r in rows if r['expected']==k)) for k in labels}
    metrics={'five_card_histogram':dict(zip(e.HANDS,counts)),'test_seed':713,'samples':len(rows),
             'correct_route_and_cards':sum(r['correct'] for r in rows),
             'decisions_after_validation':matrix,'classifier_before_validation':{
             k:dict(Counter(r['choice'] for r in rows if r['expected']==k)) for k in labels},
             'mistakes':[r for r in rows if not r['correct']]}
    data=json.dumps(metrics,indent=2)
    print(data)
    Path(__file__).with_name('benchmark.json').write_text(data,encoding='utf-8')
