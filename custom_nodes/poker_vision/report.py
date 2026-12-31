"""Printable analysis. The machine-readable result is stored separately."""
from PIL import Image, ImageDraw
from .engine import DECK,HANDS
from .vision import text,tiles

DARK='#0a2427'
PALE='#f4f3e9'
GOLD='#ebca86'
MINT='#8ce2bf'
DIM='#a5c4c1'
COLORS={'outs':'#9ae7bd','dirty':'#ffd593','danger':'#ffb0a7',
        'split':'#c6bdf8','improve':'#a2dbf4','other':'#204347'}
LABEL={'outs':'Take lead','dirty':'Better, behind','danger':'Lose lead',
       'split':'Tie','improve':'Upgrade','other':'Other'}


def report(decision, analysis=None):
    im=Image.new('RGB',(1440,1060 if analysis else 350),DARK)
    d=ImageDraw.Draw(im)
    def tx(x,y,s,size=21,color=PALE,b=False,anchor='lm'):
        text(d,(x,y),s,size,color,b,anchor)
    tx(48,48,'POKER   /   VISION',23,GOLD,True)
    tx(1390,48,'%s    /    %s    %.2f%%    /    threshold %.2f' % (
        decision['model'].upper(),decision['choice'].upper(),
        decision['confidence']*100,decision['threshold']),19,DIM,False,'rm')
    d.line((48,88,1392,88),fill='#315356',width=2)
    if not analysis:
        tx(48,155,'REVIEW   /   Check the source image',37,GOLD,True)
        tx(48,232,decision['reason'],25)
        tx(48,295,'No probabilities calculated. Verify the table layout and card identities.',20,DIM)
        return im
    r=analysis
    for x,label,cards,sub in (
        (48,'HERO',r['hero'],r['hero_hand']),
        (440,'BOARD    /    '+r['street'].upper(),r['board'],''),
        (1080,'OPPONENT',r['villain'] or ['??']*2,r['opponent_hand'] or 'Random hand')):
        tx(x,126,label,18,DIM,True)
        for i,k in enumerate(cards):
            im.paste(tiles()[k].resize((74,97),Image.Resampling.LANCZOS),(x+85*i,152))
        tx(x,278,sub,21,PALE,True)
    tx(440,278,'    /    '.join('%s %.2f%%'%(s['street'].title(),s['equity']*100)
                                for s in r['history']),19,GOLD)
    st=r['final']
    for i,(k,name,col) in enumerate((('equity','EQUITY',GOLD),('win','WIN',MINT),
                                      ('tie','TIE',PALE),('loss','LOSS','#ffb0a7'))):
        x=48+346*i
        tx(x,343,name,17,DIM,True)
        tx(x,391,'%.2f%%'%(100*st[k]),42,col,True)
    x=48
    for k,color in [('win',MINT),('tie','#c6bdf8'),('loss','#ffb0a7')]:
        end=x+1344*st[k]
        if end>x:
            d.rectangle((x,439,end,451),fill=color)
        x=end
    if r['next_cards']:
        tx(48,501,'Next card',26,PALE,True)
        tx(1392,501,'Each tile shows final equity after that card',18,DIM,False,'rm')
        for i,k in enumerate(DECK):
            x=48+(i%13)*104
            y=542+(i//13)*80
            info=r['next_cards'].get(k)
            if info:
                col=COLORS[info['group']]
                ink=DARK if info['group']!='other' else PALE
                d.rounded_rectangle((x,y,x+96,y+72),10,fill=col)
                tx(x+48,y+21,k,22,ink,True,'mm')
                tx(x+48,y+51,'%.1f%%'%(info['final']['equity']*100),18,ink,False,'mm')
            else:
                tx(x+48,y+36,k,20,'#57787a',False,'mm')
        x=48
        for group,cards in r['groups'].items():
            if not cards:
                continue
            d.rounded_rectangle((x,884,x+20,904),5,fill=COLORS[group])
            tx(x+32,894,LABEL[group]+'  '+str(len(cards)),18)
            x+=232
        tx(48,947,'s = spades       h = hearts       d = diamonds       c = clubs       T = 10',18,DIM)
    else:
        tx(48,526,{'win':'Hero wins','loss':'Opponent wins','tie':'Split pot',
                    'unknown':'All possible opponent hands'}[r['current']],42,PALE,True)
        tx(48,600,'River complete. No further community cards.',24,DIM)
        for i, (k,label) in enumerate((('wins','Wins'),('ties','Ties'),('losses','Losses'))):
            tx(48,691+i*65,label,23,DIM)
            tx(315,691+i*65,f'{st[k]:,}',26,PALE,True)
    d.line((48,982,1392,982),fill='#315356',width=2)
    tx(48,1020,f"Exact enumeration    /    {st['total']:,} outcomes    /    {r['boards']:,} final boards",18,DIM)
    tx(1392,1020,'TEXAS HOLD’EM    /    HEADS-UP',17,GOLD,True,'rm')
    return im
