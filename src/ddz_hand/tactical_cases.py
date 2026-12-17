"""Constructed rank-level local fixtures, not claims of reachable full deals."""
from ddz_core.cards import counts_from_ranks as c
from ddz_core.rules import generate_plays,pattern_from_action
from ddz_core.actions import Action,ActionKind
from ddz_hand.proof import solve,verify
from ddz_hand.exact_features import partition_summary

# Gold assertions are structural or sufficient public proofs, never heuristic win labels.
CASES=(
    ("straight_split","structure","3 4 5 6 7 2","8 9",1,"5","3 4 5 6 7",None),
    ("pair_chain_split","structure","3 3 4 4 5 5 A","6 7",1,"4","3 3 4 4 5 5",None),
    ("airplane_split","structure","3 3 3 4 4 4 5 6","7 8",1,"3","3 3 3 4 4 4 5 6",None),
    ("bomb_split","structure","7 7 7 7 3 4","8 9",1,"7","7 7 7 7 3 4",None),
    ("high_first","proof","BJ 3","A 2",1,"3","BJ",None),
    ("rocket_first","proof","SJ BJ 3 4 5 6 7","8 9 10 J Q K",3,"3","SJ BJ",None),
    ("bomb_then_single","proof","7 7 7 7 3","8 9 10 J",2,"3","7 7 7 7",None),
    ("reply_then_finish","proof","BJ 3","A 2",1,"PASS","BJ","K"),
    ("teammate_lead_finish","proof","A A","3 4",1,"PASS","A A","K K"),
    ("urgent_enemy","proof","2 3","A K",1,"3","2",None),
    ("no_certificate","unknown","3 5","A 2",1,"3",None,None),
    ("must_pass","unknown","3 5","A 2",1,"PASS",None,"K"),
)

def rank(s):
    return c(*s.split())

def action_for(legal,s):
    if s=="PASS":
        return next(a for a in legal if a.kind==ActionKind.PASS)
    return next(a for a in legal if a.kind==ActionKind.PLAY and a.counts==rank(s))

def evaluate_cases():
    rows=[]
    for name,kind,hs,ps,capacity,bad,good,lead in CASES:
        h,p=rank(hs),rank(ps)
        last=pattern_from_action(action_for(generate_plays(rank(lead)),lead)) if lead else None
        legal=generate_plays(h,last)
        if last:
            legal+=(Action.simple(ActionKind.PASS),)
        a=action_for(legal,bad)
        result=solve(h,p,capacity,legal,preferred=a)
        row={"id":name,"category":kind,"hand":hs,"unseen":ps,"capacity":capacity,"lead":lead,
             "baseline":a.to_dict(),"expected":good,"status":result.status,
             "witness":[x.to_dict() for x in result.sequence],"states":result.states}
        if kind=="structure":
            b=action_for(legal,good)
            original,exact=partition_summary(h)
            def loss(move):
                plan,known=partition_summary(tuple(x-y for x,y in zip(h,move.counts)))
                assert exact and known
                return 1+len(plan)-len(original)
            row.update(bad_loss=loss(a),good_loss=loss(b))
            row["passed"]=row["bad_loss"]>row["good_loss"]
        elif kind=="proof":
            b=action_for(legal,good)
            row["passed"]=bool(result.sequence and result.sequence[0]==b and verify(h,p,capacity,legal,result.sequence))
        else:
            row["passed"]=result.status=="unknown"
        rows.append(row)
    return rows
