"""Queue branches on a running, local ComfyUI and verify the resulting JSON."""
import argparse
import csv
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE=Path(__file__).parent


def exchange(url, data=None):
    req=Request(url, data=None if data is None else json.dumps(data).encode(),
                headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=60) as res:
            return json.load(res)
    except HTTPError as e:
        raise RuntimeError(e.read().decode('utf-8','replace')) from e


def queue(graph,port=8188,timeout=600):
    base=f'http://127.0.0.1:{port}'
    reply=exchange(base+'/prompt',{'prompt':graph})
    task=reply['prompt_id']
    start=time.monotonic()
    while time.monotonic()-start<timeout:
        time.sleep(.5)
        entry=exchange(base+'/history/'+task).get(task)
        if entry:
            if entry.get('status',{}).get('status_str')=='error' or not entry.get('outputs',{}).get('8',{}).get('images'):
                raise RuntimeError(json.dumps(entry.get('status',{}),ensure_ascii=False)[-3200:])
            return entry['outputs']['8']['images'][0]
    raise TimeoutError(task)


CASES = [
    ('01_flop', 'flop', 417, 990, 14),
    ('02_turn_quads', 'turn', 2, 44, 2),
    ('03_river_win', 'river', 1, 1, 0),
    ('09_review', 'review', None, None, None),
]


def verify(result, case, model):
    """Validate a saved report. A safe D3 rejection is counted separately."""
    name,expected,wins,total,outs=case
    d,a=result['decision'],result['analysis']
    if d['model'] != model:
        raise ValueError(f'{name}: expected {model}, got {d["model"]}')
    if d['route']=='review':
        if a is not None or not d.get('reason'):
            raise ValueError(f'{name}: an invalid review report')
        if expected=='review':
            return 'PASS'
        if model=='d3':
            return 'ABSTAIN'
        raise ValueError(f'{name}: unexpected rejection: {d["reason"]}')
    if d['route']!=expected or not a or a['street']!=expected:
        raise ValueError(f'{name}: expected {expected}, got {d["route"]}')
    actual=(a['final']['wins'],a['final']['total'],len(a['groups']['outs']))
    if actual!=(wins,total,outs):
        raise ValueError(f'{name}: wrong outcome counts {actual}')
    return 'PASS'


def execute(root,port=8188,model='local'):
    root=Path(root)
    rows=[]
    workflow='03_D3_Lite.api.json' if model=='d3' else '02_Load_image.api.json'
    for case in CASES:
        name,expected=case[:2]
        graph=json.loads((BASE/'workflows'/workflow).read_text('utf-8'))
        graph['1']['inputs']['image']='pv_'+name+'.png'
        graph['2']['inputs']['model']=model
        item=queue(graph,port)
        png=root/'output'/item['subfolder']/item['filename']
        if not png.is_file():
            raise FileNotFoundError(png)
        result=json.loads(png.with_suffix('.json').read_text('utf-8'))
        decision=result['decision']
        a=result['analysis']
        status=verify(result,case,model)
        print(status,name,decision['choice'],round(decision['confidence'],4),'->',decision['route'],decision['reason'])
        rows.append(dict(image=graph['1']['inputs']['image'],model=model,expected=expected,
                         choice=decision['choice'],score=round(decision['confidence'],6),
                         route=decision['route'],status=status,
                         wins=a['final']['wins'] if a else '',outcomes=a['final']['total'] if a else '',
                         equity=a['final']['equity'] if a else '',file=png.name,reason=decision['reason']))
        if len(rows)==len(CASES):
            dest=png.parent/f'checks_{model}.csv'
            with dest.open('w',newline='',encoding='utf-8-sig') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print('Report:',dest)
        yield png,result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('comfy_root',type=Path)
    p.add_argument('--port',default=8188,type=int)
    p.add_argument('--model',choices=['local','d3'],default='local')
    args=p.parse_args()
    for png,_ in execute(args.comfy_root,args.port,args.model):
        print(png)
