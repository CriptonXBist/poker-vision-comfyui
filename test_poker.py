import itertools
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from custom_nodes import poker_vision as pv
from custom_nodes.poker_vision import engine as e, vision as v
from poker import SAMPLES, run, dataset
from workflows import build
from comfy_check import CASES, verify


def score(codes):
    return e.rank(e.mask_of(e.parse(codes)))


class PokerMath(unittest.TestCase):
    def test_examples(self):
        r=e.analyze(*SAMPLES['01_flop'])
        self.assertEqual((r['final']['wins'],r['final']['losses']),(417,573))
        self.assertEqual(len(r['groups']['outs']),14)
        self.assertIn('Qs',r['groups']['dirty'])
        self.assertEqual(r['next_cards']['Qs']['final']['wins'],2)
        self.assertEqual(r['next_cards']['Qs']['final']['total'],44)
        self.assertEqual(r['next_cards']['Ts']['final']['wins'],44)
        a=e.analyze(*SAMPLES['02_turn_quads'])
        self.assertEqual(set(a['groups']['outs']),{'5s','Ts'})
        self.assertEqual(e.analyze(*SAMPLES['04_turn_blank'])['final']['wins'],13)
        b=e.analyze(*SAMPLES['03_river_win'])
        self.assertFalse(b['next_cards'])
        self.assertEqual(b['hero_hand'],'Straight flush')
        self.assertEqual(b['final']['wins'],1)
        self.assertEqual(e.analyze(*SAMPLES['05_river_split'])['final']['equity'],.5)
        self.assertEqual(e.analyze(*SAMPLES['07_behind'])['final']['wins'],0)
        self.assertIn('Tc',e.analyze(*SAMPLES['08_protect'])['groups']['danger'])

    def test_unknown(self):
        r=e.analyze(*SAMPLES['06_unknown'])
        st=r['final']
        self.assertEqual((st['wins'],st['ties'],st['losses']),(679509,31032,359649))
        self.assertEqual(st['total'],1070190)
        self.assertFalse(r['groups']['outs'])
        self.assertEqual(r['next_cards']['Qs']['final']['total'],45540)
        self.assertEqual(e.analyze('Ah Kd','As Kh Ad 2s 3d')['final']['total'],990)
        self.assertEqual(e.analyze('2h 7c','Ts Js Qs Ks As')['final']['ties'],990)

    def test_duplicates_and_shape(self):
        for args in [('KhKh','5d6h7s'),('AsQc','5d6h7s','AsKd'),('8dKd','AsTh'),
                     ('9xTh','8d7h6s'),('9dTh','8d7h6s','Ad')]:
            with self.assertRaises(ValueError):
                e.analyze(*args)
        self.assertEqual(e.parse('10♠, A♥'), ['Ts','Ah'])

    def test_ranking(self):
        self.assertGreater(score('2h 3d 4s 5h 6c'),score('Ac 2h 3d 4s 5h'))
        self.assertGreater(score('As Ah Ac Kc Ks Kd 3h'),score('As Ah Ac Qc Qs Jd Jh'))
        self.assertGreater(score('As Ah Kc Ks Qh Qc Js'),score('As Ah Kc Ks Jc Th 9s'))
        self.assertGreater(score('8s 7s 9s 6s Qd Qs 5s'), score('Qc Qh 9s 6s Qd Qs 5s'))
        rng=random.Random(44)
        for _ in range(5000):
            cards=rng.sample(e.DECK,7)
            self.assertEqual(score(cards),max(score(c) for c in itertools.combinations(cards,5)))

    def test_group_and_probability_invariants(self):
        for key in list(SAMPLES)[:-1]:
            r=e.analyze(*SAMPLES[key])
            self.assertEqual(sum(r['final_hands'].values()),r['boards'])
            if r['next_cards']:
                self.assertAlmostEqual(sum(r['next_probabilities'].values()),1)
                self.assertAlmostEqual(sum(k['final']['equity'] for k in r['next_cards'].values())/
                                       len(r['next_cards']),r['final']['equity'])
                self.assertEqual(sorted(itertools.chain(*r['groups'].values())),sorted(r['next_cards']))


class Decisions(unittest.TestCase):
    def test_archive_integrity(self):
        for case in CASES:
            path=Path(__file__).parent/'examples'/(case[0]+'.json')
            data=json.loads(path.read_text('utf-8'))
            self.assertEqual(verify(data,case,'local'),'PASS')
        data['decision']['model']='d3'
        self.assertEqual(verify(data,CASES[0],'d3'),'ABSTAIN')
        data['analysis']={'unexpected':True}
        with self.assertRaises(ValueError):
            verify(data,CASES[0],'d3')

    def test_saved_graphs_match_source(self):
        folder=Path(__file__).parent/'workflows'
        for name,source,model in [('01_Enter_cards','cards','local'),('02_Load_image','image','local'),
                                  ('03_D3_Lite','image','d3')]:
            for suffix,generated in zip(['.json','.api.json'],build(source,model)):
                self.assertEqual(json.loads((folder/(name+suffix)).read_text('utf-8')),generated)

    def test_cards(self):
        for c in e.DECK:
            other=[a for a in e.DECK if c!=a][:4]
            im=v.table([c,other[0]],other[1:])
            self.assertEqual(v.read_table(im)['hero'][0],c)
        self.assertTrue(all(row['correct'] for row in dataset(24)))

    def test_invalid_images(self):
        im=v.table(*SAMPLES['01_flop'])
        self.assertEqual(v.decide(im,1.0)['route'],'review')
        self.assertEqual(v.decide(im,inference=lambda _: {'turn':1.0})['route'],'review')
        self.assertEqual(v.decide(im,inference=lambda _: {'flop':.6,'turn':.4})['route'],'review')
        self.assertEqual(v.decide(im,inference=lambda _: {'flop':float('nan')})['route'],'review')
        self.assertEqual(v.decide(im.resize((320,180)))['route'],'review')
        im.paste(v.tiles()['8s'],v.BOARD[2])
        self.assertEqual(v.decide(im)['route'],'review')
        self.assertIsNone(run(Image.new('RGB',v.SIZE))['analysis'])

    def test_selected_branch_only(self):
        for name in ('01_flop','02_turn_quads','03_river_win','09_review'):
            im=v.table(*SAMPLES[name])
            if 'review' in name:
                ImageDraw.Draw(im).rectangle((441,300,526,414),fill='#344845')
            with patch.object(pv,'pil',lambda x:x):
                dec,=pv.Decision().run(im,'local',.65)
            router=pv.Route()
            key=dec['route']
            self.assertEqual(router.check_lazy_status(dec),[key])
            node=pv.NODE_CLASS_MAPPINGS['PV'+key.title()]()
            result,=node.run(dec)
            self.assertEqual(router.check_lazy_status(dec,**{key:result}),[])
            self.assertIs(router.run(dec,**{key:result})[0],result)
            self.assertEqual(result['analysis'] is None, key=='review')
            self.assertEqual(pv.report(**result).width,1440)

    def test_graph(self):
        for src,model in [('cards','local'),('image','local'),('image','d3')]:
            visual,api=build(src,model)
            nodes={n['id']:n for n in visual['nodes']}
            for i,a,slot,b,index,t in visual['links']:
                self.assertIn(i,nodes[a]['outputs'][slot]['links'])
                port=nodes[b]['inputs'][index]
                self.assertEqual((port['type'],port['link']),(t,i))
                self.assertEqual(api[str(b)]['inputs'][port['name']],[str(a),slot])
            for i,n in nodes.items():
                if n['type'].startswith('PV'):
                    cls=pv.NODE_CLASS_MAPPINGS[n['type']]
                    self.assertEqual(set(cls.INPUT_TYPES()['required']),set(api[str(i)]['inputs']))
            self.assertEqual(set(api['7']['inputs']),{'decision','flop','turn','river','review'})


if __name__=='__main__':
    unittest.main(verbosity=2)
