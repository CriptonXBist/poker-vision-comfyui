"""Poker Vision custom nodes. Python-only tools do not import Torch or ComfyUI."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .engine import STREETS, with_history
from .vision import BOX, decide, table
from .report import report

D3_WEIGHTS='d3_lite_bf16.safetensors'
MODES=['local','d3']
CRITERIA="""flop: Exactly three cards are visible, followed by two empty slots.
turn: Exactly four cards are visible, followed by one empty slot.
river: All five playing cards are visible.
review: Invalid board, fewer than three cards, unreadable or obstructed image."""


def tensor(im):
    import torch
    return torch.from_numpy(np.array(im.convert('RGB'),dtype=np.float32)/255).unsqueeze(0)


def pil(image):
    if image.ndim!=4 or image.shape[0]!=1 or image.shape[-1]!=3:
        raise ValueError('One RGB table image per job')
    data=image[0].detach().cpu().numpy()
    return Image.fromarray(np.rint(np.clip(data,0,1)*255).astype(np.uint8))


@lru_cache(maxsize=1)
def _load_d3():
    from nodes import NODE_CLASS_MAPPINGS as registry
    if not {'LoadTypedDecisionModel','TypedDecision'}.issubset(registry):
        raise RuntimeError('Install ComfyUI-TypedDecision as described in README or choose local')
    model=registry['LoadTypedDecisionModel'].execute(
        backbone=D3_WEIGHTS,adapter={'adapter':'d3','debias':True,'fps':2.0}).result[0]
    return model,registry['TypedDecision']


def d3_scores(im):
    model, cls=_load_d3()
    mode={'mode':'choice','instructions':'Count the face-up community playing cards in the single horizontal row. Ignore empty dark green spaces. Which poker street is visible?',
          'criteria':CRITERIA}
    result=cls.execute(mode=mode,model=model,state='Texas Holdem board only. Five positions.',
                       images={'image_0':tensor(im.crop(BOX))},threshold=0.0).result
    if result[4]:
        return {'review':1.0}
    return json.loads(result[5])['probabilities']


class Base:
    CATEGORY='Poker Vision'
    FUNCTION='run'


class Table(Base):
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'hero':('STRING',{'default':'8s 7s'}),
                            'board':('STRING',{'default':'9s 6s Qd'}),
                            'opponent':('STRING',{'default':'Qh Qc'})}}
    RETURN_TYPES=('IMAGE',)

    def run(self,hero,board,opponent):
        return (tensor(table(hero,board,opponent)),)


class Decision(Base):
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'image':('IMAGE',),'model':(MODES,),
                            'threshold':('FLOAT',{'default':.65,'min':0.,'max':1.,'step':.01})}}
    RETURN_TYPES=('PV_DECISION',)
    RETURN_NAMES=('decision',)

    def run(self,image,model,threshold):
        if model not in MODES:
            raise ValueError('Unknown model')
        d=decide(pil(image), threshold, model, d3_scores if model=='d3' else None)
        print('[PokerVision] model=%s choice=%s p=%.5f route=%s'%(model,d['choice'],d['confidence'],d['route']))
        return (d,)


class Branch(Base):
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'decision':('PV_DECISION',)}}
    RETURN_TYPES=('PV_RESULT',)
    RETURN_NAMES=('analysis',)

    def run(self,decision):
        if decision['route']!=self.street:
            raise RuntimeError('Only the selected branch should be evaluated')
        print('[PokerVision] executing '+self.street)
        if self.street=='review':
            return ({'decision':decision,'analysis':None},)
        if len(decision['deal']['board'])!=self.size:
            raise ValueError('Street mismatch')
        result=with_history(decision['deal'])
        return ({'decision':decision,'analysis':result},)


class Flop(Branch):
    street,size='flop',3


class Turn(Branch):
    street,size='turn',4


class River(Branch):
    street,size='river',5


class Review(Branch):
    street,size='review',None


class Route(Base):
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'decision':('PV_DECISION',),
                            **{k:('PV_RESULT',{'lazy':True}) for k in STREETS+('review',)}}}
    RETURN_TYPES=('PV_RESULT',)
    RETURN_NAMES=('selected',)

    def check_lazy_status(self,decision,flop=None,turn=None,river=None,review=None):
        key=decision['route']
        return [key] if {'flop':flop,'turn':turn,'river':river,'review':review}[key] is None else []

    def run(self,decision,flop=None,turn=None,river=None,review=None):
        result={'flop':flop,'turn':turn,'river':river,'review':review}[decision['route']]
        if result is None or result['decision']!=decision:
            raise RuntimeError('Missing result for selected route')
        return (result,)


class Archive(Base):
    OUTPUT_NODE=True
    RETURN_TYPES=()

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'result':('PV_RESULT',)},
                'hidden':{'prompt':'PROMPT','extra_pnginfo':'EXTRA_PNGINFO'}}

    def run(self,result,prompt=None,extra_pnginfo=None):
        import folder_paths
        from nodes import SaveImage
        route=result['decision']['route']
        out=SaveImage().save_images(tensor(report(**result)),'PokerVision/'+route,prompt,extra_pnginfo)
        info=out['ui']['images'][0]
        dest=Path(folder_paths.get_output_directory())/info['subfolder']/info['filename']
        dest.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return {'ui':out['ui']}


NODE_CLASS_MAPPINGS={'PVTable':Table,'PVDecision':Decision,'PVFlop':Flop,'PVTurn':Turn,
                     'PVRiver':River,'PVReview':Review,'PVRoute':Route,'PVArchive':Archive}
NODE_DISPLAY_NAME_MAPPINGS={'PVTable':'PV · Table generator','PVDecision':'PV · Street classifier',
    'PVFlop':'PV · Flop / two cards','PVTurn':'PV · Turn / one card','PVRiver':'PV · River / showdown',
    'PVReview':'PV · Manual review','PVRoute':'PV · Lazy route','PVArchive':'PV · Save PNG + JSON'}
