"""Offline CLI, test cases and reproducible dataset generation."""
import argparse
import json
from pathlib import Path
import random
from PIL import Image,ImageDraw,ImageEnhance
from custom_nodes.poker_vision import vision, report
from custom_nodes.poker_vision.engine import DECK, with_history, validate, STREETS

ROOT=Path(__file__).resolve().parent
SAMPLES={
    '01_flop':('8s 7s','9s 6s Qd','Qh Qc'),
    '02_turn_quads':('8s 7s','9s 6s Qd Qs','Qh Qc'),
    '03_river_win':('8s 7s','9s 6s Qd Qs 5s','Qh Qc'),
    '04_turn_blank':('8s 7s','9s 6s Qd 2c','Qh Qc'),
    '05_river_split':('As 2h','Td Jd Qc Ks Ah','3h 4h'),
    '06_unknown':('8s 7s','9s 6s Qd',''),
    '07_behind':('Ac Kc','2c 2d 3h 6c','2h 6h'),
    '08_protect':('Ah Ad','Ac Kc Qc','Jc Js'),
    '09_review':('8s 7s','9s 6s Qd','Qh Qc')
}


def save(result, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    report(**result).save(path.with_suffix('.png'))


def run(im, threshold=.65):
    d=vision.decide(im,threshold)
    return dict(decision=d,analysis=with_history(d['deal']) if d['route']!='review' else None)


def demo(root):
    (root/'input').mkdir(parents=True,exist_ok=True)
    for name,triple in SAMPLES.items():
        im=vision.table(*triple)
        if 'review' in name:
            ImageDraw.Draw(im).rectangle((441,300,526,414),fill='#344845')
        im.save(root/'input'/('pv_'+name+'.png'))
        res=run(im)
        expected='review' if 'review' in name else STREETS[len(triple[1].split())-3]
        if res['decision']['route']!=expected:
            raise RuntimeError((name,res['decision']))
        save(res,root/'examples'/name)
        print(name,res['decision']['route'],res['analysis']['final'] if res['analysis'] else res['decision']['reason'])


def dataset(size,folder=None,seed=2026):
    rng=random.Random(seed)
    rows=[]
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
    for i in range(size):
        n=3+i%3
        cs=rng.sample(DECK,4+n)
        truth=validate(cs[:2],cs[4:],cs[2:4] if rng.randrange(2) else [])
        im=vision.table(**truth)
        brightness=rng.uniform(.78,1.08)
        im=ImageEnhance.Brightness(im).enhance(brightness)
        label=STREETS[n-3]
        if i%4==3:
            label='review'
            x,y=rng.choice(vision.BOARD[:n])
            ImageDraw.Draw(im).rectangle((x+10,y+12,x+99,y+134),fill='#4e4e53')
        decision=vision.decide(im)
        file=f'table_{i:05d}.png'
        if folder:
            im.save(folder/file)
        rows.append(dict(file=file,expected=label,truth=truth,brightness=brightness,
                         choice=decision['choice'],route=decision['route'],
                         score=decision['confidence'],reason=decision['reason'],
                         correct=decision['route']==label and (label=='review' or decision['deal']==truth)))
    if folder:
        (folder/'labels.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--train',action='store_true')
    p.add_argument('--dataset',type=int,default=0)
    p.add_argument('--hero',default='8s 7s')
    p.add_argument('--board',default='9s 6s Qd')
    p.add_argument('--opponent',default='Qh Qc',help="Two cards or '?' for random")
    p.add_argument('--image',type=Path)
    p.add_argument('--threshold',type=float,default=.65)
    p.add_argument('--out',type=Path,default=ROOT/'output')
    args=p.parse_args()
    if args.train:
        vision.train()
    if args.demo:
        demo(ROOT)
    elif args.dataset:
        rows=dataset(args.dataset,args.out)
        print('Correct decisions and accepted cards:',sum(r['correct'] for r in rows),'/',len(rows))
    elif not args.train:
        args.out.mkdir(exist_ok=True,parents=True)
        if args.image:
            with Image.open(args.image) as f:
                im=f.convert('RGB')
        else:
            im=vision.table(args.hero,args.board,'' if args.opponent=='?' else args.opponent)
            im.save(args.out/'input.png')
        result=run(im,args.threshold)
        save(result,args.out/'report')
        a=result['analysis']
        print(result['decision'])
        if a:
            print(a['final'],a['groups'])
        print(args.out.resolve())
