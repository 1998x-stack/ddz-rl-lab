"""Public state and behavior features; no seed, truth, or future events."""
from ddz_core.actions import PatternKind
from .constraints import context,current_events

BASE_DIM=99
HISTORY_DIM=195
DIM=BASE_DIM+HISTORY_DIM
BIDS=("CALLED","DECLINE_CALL","ROBBED","DECLINE_ROB")
PATTERNS=tuple(p.value for p in PatternKind)
PASS_TYPES=("SINGLE","PAIR","TRIPLE")

def encode(obs,c=None,*,history=True):
    c=c or context(obs)
    left,right=c.seats
    base=[v/4 for arr in (obs.own_counts,c.pool,c.fixed_left,c.fixed_right,
                          obs.played_counts_by_seat[left],obs.played_counts_by_seat[right]) for v in arr]
    seats=(obs.seat,left,right)
    base.extend(obs.remaining_counts[s]/20 for s in seats)
    base.extend(float(obs.landlord==s) for s in seats)
    base.extend(float(obs.first_bidder==s) for s in seats)
    assert len(base)==BASE_DIM
    if not history:
        return tuple(base+[0.]*HISTORY_DIM)
    bid=[[0]*4 for _ in seats]
    passes=[[0]*45 for _ in seats]
    played=[[0]*14 for _ in seats]
    totals=[[0]*2 for _ in seats]
    lead=None
    leader=None
    for e in current_events(obs):
        if e.kind=="TRICK_RESET":
            lead=leader=None
            continue
        if e.actor is None:
            continue
        s=seats.index(e.actor)
        if e.kind in BIDS:
            bid[s][BIDS.index(e.kind)]+=1
        elif e.kind=="PLAYED":
            lead=e.public["pattern"]
            leader=e.actor
            played[s][PATTERNS.index(lead[0])]+=1
        elif e.kind=="PASS":
            teammate=(leader is not None and leader!=obs.landlord and e.actor!=obs.landlord)
            totals[s][int(teammate)]+=1
            # A PASS on an enemy lead is soft evidence, not a hard exclusion.
            if lead and not teammate and lead[0] in PASS_TYPES:
                passes[s][PASS_TYPES.index(lead[0])*15+lead[1]]+=1
    extra=[min(n,4)/4 for s in range(3) for group in (bid[s],passes[s],played[s],totals[s]) for n in group]
    assert len(extra)==HISTORY_DIM
    return tuple(base+extra)
