"""P006 original synthetic multi-folder multinomial NB, no mailbox adapter."""
import json,math,re
from collections import Counter
from pathlib import Path

def tokens(text):
    return re.findall('[a-z]+',text.lower())

def train(rows):
    if not rows or len({r['id'] for r in rows})!=len(rows): raise ValueError('unique nonempty training IDs required')
    folders=sorted({r['folder'] for r in rows})
    if len(folders)<3 or 'review' in folders:
        raise ValueError('at least three real folders required')
    counts={f:Counter() for f in folders}
    docs=Counter()
    for row in rows:
        counts[row['folder']].update(tokens(row['text']))
        docs[row['folder']]+=1
    vocabulary=sorted(set().union(*counts.values()))
    return {'folders':folders,'vocabulary':vocabulary,'train_ids':[r['id'] for r in rows],
            'prior':{f:math.log(docs[f]/len(rows)) for f in folders},
            'likelihood':{f:{t:math.log((counts[f][t]+1)/(sum(counts[f].values())+len(vocabulary))) for t in vocabulary} for f in folders},
            'policy':{'minimum_probability':0.75,'minimum_margin':0.25,'minimum_known_fraction':0.5}}

def plan(model,row):
    if not isinstance(row.get('text'),str) or not row['text'].strip() or len(row['text'])>20000: raise ValueError('nonempty bounded message text required')
    words=tokens(row['text']); known=[w for w in words if w in model['vocabulary']]
    scores={f:model['prior'][f]+sum(model['likelihood'][f][w] for w in known) for f in model['folders']}
    offset=max(scores.values()); exps={f:math.exp(s-offset) for f,s in scores.items()}
    probs={f:v/sum(exps.values()) for f,v in exps.items()}
    ranked=sorted(probs,key=probs.get,reverse=True)
    p=model['policy']; best=ranked[0]
    confident=bool(known) and len(known)/max(1,len(words))>=p['minimum_known_fraction'] and probs[best]>=p['minimum_probability'] and probs[best]-probs[ranked[1]]>=p['minimum_margin']
    return {'id':row['id'],'folder':best if confident else 'review','probabilities':probs,'action':'DRY_RUN_ONLY','moves':0,'sends':0}

def evaluate(model,rows):
    if set(model['train_ids']) & {r['id'] for r in rows}: raise ValueError('split overlap')
    plans=[plan(model,r) for r in rows]
    confusion={f:{g:0 for g in [*model['folders'],'review']} for f in model['folders']}
    for row,p in zip(rows,plans): confusion[row['folder']][p['folder']]+=1
    f1=[]
    for f in model['folders']:
        tp=confusion[f][f]; fp=sum(confusion[g][f] for g in model['folders'] if g!=f); fn=sum(confusion[f][g] for g in confusion[f] if g!=f)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return {'macro_f1':sum(f1)/len(f1),'coverage':sum(p['folder']!='review' for p in plans)/len(plans),'confusion_matrix':confusion,'plans':plans}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    data=json.loads(Path(__file__).with_name('fixture.json').read_text());m=train(data['train'])
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'model.json').write_text(json.dumps(m,indent=2))
    m=json.loads((a.out/'model.json').read_text())
    result=evaluate(m,data['holdout']);result['abstention_plans']=[plan(m,r) for r in data['abstention']]
    (a.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
