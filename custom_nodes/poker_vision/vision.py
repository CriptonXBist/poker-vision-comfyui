"""Fixed layout renderer, card templates and a trained, pixel-only street classifier."""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .engine import DECK, STREETS, validate

BASE = Path(__file__).parent
W, H = 128, 168
SIZE = 1280,720
BOARD = tuple((276+150*i,276) for i in range(5))
HERO = ((501,513),(651,513))
OPP = ((501,39),(651,39))
SLOTS = HERO+OPP+BOARD
BOX = (254,256,1026,464)
KEYS = DECK + ('--','??')
LABELS = ('review','review','review') + STREETS


@lru_cache(None)
def font(size, bold=False):
    for file in (['DejaVuSans-Bold.ttf','arialbd.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if bold
                 else ['DejaVuSans.ttf','arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']):
        try:
            return ImageFont.truetype(file,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, xy, string, size, color, bold=False, anchor='lm'):
    d.text(xy,str(string),font=font(size,bold),fill=color,anchor=anchor)


def design(card):
    # Draw once, distribute the exact same reference tiles to every platform.
    im = Image.new('RGB',(W*3,H*3),'#103d37')
    d = ImageDraw.Draw(im)
    rect = (2,2,W*3-3,H*3-3)
    if card == '--':
        d.rounded_rectangle(rect,33,fill='#123e38',outline='#397069',width=4)
    elif card == '??':
        d.rounded_rectangle(rect,33,fill='#295653',outline='#a8c7bf',width=5)
        for i in range(9,124,10):
            d.line((i*3,45,i*3,459),fill='#386966',width=6)
        d.ellipse((118,181,266,329),fill='#143b38')
        text(d,(192,250),'?',94,'#c6e5d6',True,'mm')
    else:
        d.rounded_rectangle(rect,33,fill='#fffaf0')
        c = dict(s='#152e35',h='#ce3843',d='#2068b1',c='#14735b')[card[1]]
        value = '10' if card[0]=='T' else card[0]
        text(d,(40,94),value,148,c,True)
        s=card[1]
        def suit(x,y,r):
            if s in 'hs':
                pts = [(16*math.sin(z/40)**3,13*math.cos(z/40)-5*math.cos(z/20)
                        -2*math.cos(3*z/40)-math.cos(z/10)) for z in range(253)]
                d.polygon([(x+a*r/16,y+(-1 if s=='h' else 1)*(b+2)*r/16) for a,b in pts],fill=c)
            if s == 'd':
                d.polygon([(x,y-r),(x+.78*r,y),(x,y+r),(x-.78*r,y)],fill=c)
            if s == 'c':
                for a,b in ((0,-.52),(-.49,.18),(.49,.18)):
                    d.ellipse((x+(a-.51)*r,y+(b-.51)*r,x+(a+.51)*r,y+(b+.51)*r),fill=c)
            if s in 'sc':
                d.polygon([(x,y-.08*r),(x-.33*r,y+r),(x+.33*r,y+r)],fill=c)
        suit(301,98,43)
        suit(192,318,114)
    return im.resize((W,H),Image.Resampling.LANCZOS)


def build_atlas():
    atlas = Image.new('RGB',(9*W,6*H))
    for i,c in enumerate(KEYS):
        atlas.paste(design(c),((i%9)*W,(i//9)*H))
    atlas.save(BASE/'deck.png')
    tiles.cache_clear()
    references.cache_clear()


@lru_cache(None)
def tiles():
    with Image.open(BASE/'deck.png') as im:
        return {k:im.crop((i%9*W,i//9*H,(i%9+1)*W,(i//9+1)*H)) for i,k in enumerate(KEYS)}


def table(hero, board, villain=()):
    hand = validate(hero,board,villain)
    im = Image.new('RGB',SIZE,'#0b2928')
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((13,13,1266,706),58,fill='#103d37',outline='#386b61',width=2)
    d.rounded_rectangle((24,24,1255,695),48,outline='#21534b',width=2)
    text(d,(62,68),'POKER   /   VISION',23,'#e1c684',True)
    text(d,(62,101),'TEXAS HOLD’EM    •    HEADS-UP',14,'#87b6a9')
    text(d,(462,125),'OPPONENT',18,'#afd6c6',True,'rm')
    text(d,(462,598),'HERO',18,'#afd6c6',True,'rm')
    for y in (237,483):
        d.line((150,y,1130,y),fill='#357063',width=2)
    text(d,(75,360),'BOARD',18,'#afd6c6',True)
    cards = hand['hero']+(hand['villain'] or ['??']*2)+hand['board']+['--']*(5-len(hand['board']))
    for pos,k in zip(SLOTS,cards):
        im.paste(tiles()[k],pos)
    return im


def tile(im, pos):
    x,y=pos
    return im.crop((x,y,x+W,y+H))


def feature(card):
    return np.asarray(card.convert('L').resize((5,6),Image.Resampling.BOX),dtype=np.float32).reshape(-1)/255


def train(samples=150, seed=91):
    rng = np.random.default_rng(seed)
    bank = np.stack([feature(tiles()[c]) for c in KEYS])
    centers=[]
    for n in range(6):
        rows=[]
        for _ in range(samples):
            x = bank[list(rng.choice(52,n,replace=False))+[52]*(5-n)]
            x = x*rng.uniform(.78,1.14) + rng.normal(0,.026,x.shape)
            rows.append(np.clip(x,0,1))
        centers.append(np.mean(rows,axis=0))
    np.savez(BASE/'street.npz', centers=np.asarray(centers,np.float32), samples=samples, seed=seed)
    weights.cache_clear()


@lru_cache(None)
def weights():
    with np.load(BASE/'street.npz',allow_pickle=False) as data:
        return data['centers']


def local_model(im):
    x=np.stack([feature(tile(im,p)) for p in BOARD])
    distances=((weights()-x)**2).mean(axis=(1,2))
    logits=-distances/.009
    probs=np.exp(logits-logits.max())
    probs/=probs.sum()
    return {k:sum(float(p) for p,l in zip(probs,LABELS) if l==k)
            for k in STREETS+('review',)}


def descriptor(im):
    return np.asarray(im.resize((32,42),Image.Resampling.BILINEAR),np.float32)/255


@lru_cache(None)
def references():
    return np.stack([descriptor(tiles()[k]) for k in KEYS])


def read_table(im):
    cards=[]
    for i,pos in enumerate(SLOTS):
        x=descriptor(tile(im,pos))
        # Fit a single brightness multiplier per template. Reject poor and ambiguous matches.
        bank=references()
        gain=((bank*x).sum((1,2,3))/(bank*bank).sum((1,2,3))).clip(.70,1.22)
        err=((bank*gain[:,None,None,None]-x)**2).mean((1,2,3))
        a,b=np.argsort(err)[:2]
        if err[a]>.0013 or err[b]-err[a]<.0002:
            raise ValueError('Unclear card in slot '+str(i+1))
        cards.append(KEYS[a])
    h,v,board=cards[:2],cards[2:4],cards[4:]
    if '--' in board and any(k!='--' for k in board[board.index('--'):]):
        raise ValueError('Gap in the board')
    return validate(h, [k for k in board if k!='--'], [] if v==['??']*2 else v)


def decide(im, threshold=.65, model='local', inference=None):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold outside [0,1]')
    out=dict(route='review', model=model, threshold=threshold, choice='review',
             confidence=0.0, scores={}, reason='', deal=None)
    if im.size != SIZE:
        out['reason']='Expected a 1280 x 720 Poker Vision table'
        return out
    im=im.convert('RGB')
    scores=(inference or local_model)(im)
    if (not scores or not set(scores).issubset(set(LABELS))
            or not all(math.isfinite(p) and 0<=p<=1 for p in scores.values())
            or abs(sum(scores.values())-1)>.001):
        out['reason']='Invalid model output'
        return out
    choice=max(scores,key=scores.get)
    out.update(choice=choice,confidence=scores[choice],scores=scores)
    if choice=='review' or scores[choice]<threshold:
        out['reason']='Model rejected the board or score below threshold'
        return out
    try:
        deal=read_table(im)
        if STREETS[len(deal['board'])-3]!=choice:
            raise ValueError('Model and card reader disagree')
    except ValueError as exc:
        out['reason']=str(exc)
        return out
    out.update(route=choice,deal=deal)
    return out
