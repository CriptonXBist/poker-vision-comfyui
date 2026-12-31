"""Exact heads-up Texas hold'em. No simulations, network access or betting logic."""
from collections import Counter
from itertools import combinations
from functools import lru_cache

RANKS = '23456789TJQKA'
SUITS = 'shdc'
DECK = tuple(r+s for s in SUITS for r in RANKS)
HANDS = ('High card', 'Pair', 'Two pair', 'Three of a kind', 'Straight',
         'Flush', 'Full house', 'Quads', 'Straight flush')
STREETS = ('flop', 'turn', 'river')
UNIT = 1 << 20


def parse(text):
    if not isinstance(text, str):
        text = ' '.join(text)
    text = text.translate(str.maketrans('♠♥♦♣', SUITS)).replace('10', 'T').replace(',', ' ')
    text = ''.join(text.split())
    cards = [text[i].upper()+text[i+1:i+2].lower() for i in range(0, len(text), 2)]
    if not all(c in DECK for c in cards):
        raise ValueError('Use cards such as As Kh 10d 7c')
    return cards


def validate(hero, board, villain=()):
    hero, board, villain = map(parse, (hero, board, villain or ''))
    if len(hero) != 2 or not 3 <= len(board) <= 5 or len(villain) not in (0, 2):
        raise ValueError('Expected 2 hero cards, 3-5 board cards, 0 or 2 opponent cards')
    all_cards = hero + board + villain
    if len(set(all_cards)) != len(all_cards):
        raise ValueError('Duplicate card')
    return dict(hero=hero, board=board, villain=villain)


# Each suit occupies 13 bits. Rank masks allow direct evaluation of the best
# five of 5-7 cards without enumerating 21 five-card subsets on each call.
BITS = {card: 1 << i for i, card in enumerate(DECK)}
TOP = [m.bit_length()-1 for m in range(8192)]
KICK = [0]*8192
RUN = [0]*8192
for mask in range(1, 8192):
    KICK[mask] = (TOP[mask] << 16) | (KICK[mask ^ (1 << TOP[mask])] >> 4)
    if mask & 4111 == 4111:
        RUN[mask] = 3  # wheel
    for start in range(9):
        if (mask >> start) & 31 == 31:
            RUN[mask] = start + 4


def rank(bits):
    a, b, c, d = bits & 8191, (bits >> 13) & 8191, (bits >> 26) & 8191, bits >> 39
    ab, cd = a | b, c | d
    all_ranks = ab | cd
    f = a if a.bit_count() >= 5 else b if b.bit_count() >= 5 else (
        c if c.bit_count() >= 5 else d if d.bit_count() >= 5 else 0)
    if RUN[f]:
        return 8*UNIT + RUN[f]
    p, q = a & b, c & d
    four = p & q
    if four:
        return 7*UNIT + TOP[four]*16 + TOP[all_ranks ^ four]
    triple = (p & cd) | (q & ab)
    pair = p | q | (ab & cd)
    if triple:
        rest = pair ^ (1 << TOP[triple])
        if rest:
            return 6*UNIT + TOP[triple]*16 + TOP[rest]
    if f:
        return 5*UNIT + KICK[f]
    if RUN[all_ranks]:
        return 4*UNIT + RUN[all_ranks]
    if triple:
        return 3*UNIT + TOP[triple]*256 + (KICK[all_ranks ^ triple] >> 12)
    if pair.bit_count() >= 2:
        high = TOP[pair]
        low = TOP[pair ^ (1 << high)]
        return 2*UNIT + 256*high + low*16 + TOP[all_ranks ^ (1 << high) ^ (1 << low)]
    if pair:
        return UNIT + TOP[pair]*4096 + (KICK[all_ranks ^ pair] >> 8)
    return KICK[all_ranks]


def mask_of(cards):
    return sum(BITS[c] for c in cards)


def compare(a, b):
    return 'win' if a > b else 'loss' if a < b else 'tie'


def stats(w, t, l):
    n = w+t+l
    return dict(total=n, wins=w, ties=t, losses=l, win=w/n, tie=t/n, loss=l/n,
                equity=(w+0.5*t)/n)


def analyze(hero, board, villain=()):
    deal = validate(hero, board, villain)
    return _calculate(*(tuple(deal[k]) for k in ('hero','board','villain')))


@lru_cache(maxsize=24)
def _calculate(hero, board, villain):
    h, base, v = map(mask_of, (hero, board, villain))
    deck = [c for c in DECK if not BITS[c] & (base | h | v)]
    hand, opp = rank(h | base), rank(v | base) if v else None
    status = compare(hand, opp) if v else 'unknown'
    missing = 5-len(board)
    hist = Counter()
    by_card = {c: [0,0,0] for c in deck} if missing else {}
    wins = ties = losses = 0
    above = backdoor = 0
    for runout in combinations(deck, missing):
        table = base | mask_of(runout)
        x = rank(table | h)
        hist[HANDS[x // UNIT]] += 1
        above += x // UNIT > hand // UNIT
        if missing == 2 and x // UNIT > hand // UNIT and all(
                rank(base | h | BITS[c]) // UNIT < x // UNIT for c in runout):
            backdoor += 1
        if v:
            y = rank(table | v)
            w, t, l = int(x > y), int(x == y), int(x < y)
        else:
            remaining = [BITS[c] for c in deck if c not in runout]
            w = t = l = 0
            for p, q in combinations(remaining, 2):
                y = rank(table | p | q)
                if x > y:
                    w += 1
                elif x == y:
                    t += 1
                else:
                    l += 1
        wins += w
        ties += t
        losses += l
        for card in runout:
            sums = by_card[card]
            sums[0] += w
            sums[1] += t
            sums[2] += l
    next_cards = {}
    groups = {k: [] for k in ('outs','dirty','danger','split','improve','other')}
    for card, sums in by_card.items():
        table = base | BITS[card]
        new = rank(table | h)
        vs = rank(table | v) if v else None
        better = new // UNIT > hand // UNIT
        now = compare(new, vs) if v else 'unknown'
        if not v:
            key = 'improve' if better else 'other'
        elif now == 'tie':
            key = 'split'
        elif status != 'win' and now == 'win':
            key = 'outs'
        elif status != 'loss' and now == 'loss':
            key = 'danger'
        elif now == 'loss' and better:
            key = 'dirty'
        else:
            key = 'other'
        groups[key].append(card)
        next_cards[card] = dict(group=key, hero=HANDS[new // UNIT],
                                opponent=HANDS[vs // UNIT] if v else None,
                                current=now, final=stats(*sums))
    n = sum(hist.values())
    return dict(street=STREETS[len(board)-3], hero=list(hero), board=list(board),
                villain=list(villain), opponent_model='known' if v else 'uniform',
                current=status, hero_hand=HANDS[hand // UNIT],
                opponent_hand=HANDS[opp // UNIT] if v else None,
                final=stats(wins,ties,losses), boards=n, final_hands=dict(hist),
                probability_higher_category=above/n,
                both_cards_required=backdoor/n if missing == 2 else None,
                groups=groups, next_cards=next_cards,
                next_probabilities={k:len(cs)/len(deck) for k,cs in groups.items()} if missing else {})


def with_history(deal):
    r = analyze(**deal)
    history = []
    for n in range(3, len(deal['board'])+1):
        a = analyze(deal['hero'], deal['board'][:n], deal['villain'])
        history.append(dict(street=a['street'], equity=a['final']['equity']))
    return dict(r, history=history)
