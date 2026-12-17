"""Exact public-card constraints, in relative next/previous-seat order."""
from dataclasses import dataclass
from ddz_core.cards import full_deck, cards_to_counts, card_rank
from ddz_core.state import Phase,PlayerObservation

@dataclass(frozen=True)
class Context:
    seats: tuple[int,int]
    pool: tuple[int,...]
    fixed_left: tuple[int,...]
    fixed_right: tuple[int,...]
    free: tuple[int,...]
    target: int
    free_ids: tuple[int,...]
    left_ids: tuple[int,...]
    right_ids: tuple[int,...]

def current_events(obs):
    events=obs.public_events
    action_events={"CALLED","DECLINE_CALL","ROBBED","DECLINE_ROB","PLAYED","PASS"}
    if (not events or any(e.sequence!=i+1 for i,e in enumerate(events)) or
            sum(e.kind in action_events for e in events)!=obs.step_index):
        raise ValueError("full uninterrupted public history required")
    starts=[i for i,e in enumerate(events) if e.kind=="DEALT"]
    if not starts or events[starts[-1]].public["deal_index"]!=obs.deal_index:
        raise ValueError("complete current-deal history required")
    return events[starts[-1]:]

def context(obs: PlayerObservation)->Context:
    if obs.phase!=Phase.PLAY or obs.landlord is None:
        raise ValueError("play phase only")
    events=current_events(obs)
    grants=[e for e in events if e.kind=="LANDLORD_GRANTED"]
    if len(grants)!=1 or grants[0].actor!=obs.landlord:
        raise ValueError("missing public landlord grant")
    bottom=tuple(grants[0].public["public_bottom_cards"])
    if cards_to_counts(bottom)!=obs.public_bottom_counts:
        raise ValueError("inconsistent bottom cards")
    played=[[] for _ in range(3)]
    for e in events:
        if e.kind=="PLAYED":
            played[e.actor].extend(e.public["physical_cards"])
    if tuple(cards_to_counts(p) for p in played)!=obs.played_counts_by_seat:
        raise ValueError("incomplete played-card history")
    all_played=[c for p in played for c in p]
    own=tuple(obs.own_physical_cards)
    if cards_to_counts(own)!=obs.own_counts or len(own)!=obs.remaining_counts[obs.seat]:
        raise ValueError("inconsistent own hand")
    used=all_played+list(own)
    if len(set(used))!=len(used):
        raise ValueError("duplicate public cards")
    if set(bottom)&set(all_played)-set(played[obs.landlord]):
        raise ValueError("bottom card played by non-landlord")
    pool=set(full_deck())-set(used)
    left,right=(obs.seat+1)%3,(obs.seat+2)%3
    reserved=set(bottom)-set(all_played)
    if obs.landlord==obs.seat and not reserved<=set(own):
        raise ValueError("missing own public bottom card")
    if obs.landlord!=obs.seat and not reserved<=pool:
        raise ValueError("missing opponent public bottom card")
    lid=tuple(sorted(reserved)) if obs.landlord==left else ()
    rid=tuple(sorted(reserved)) if obs.landlord==right else ()
    free_ids=tuple(sorted(pool-set(lid)-set(rid)))
    target=obs.remaining_counts[left]-len(lid)
    if not 0<=target<=len(free_ids) or len(pool)!=obs.remaining_counts[left]+obs.remaining_counts[right]:
        raise ValueError("inconsistent seat sizes")
    if obs.remaining_counts[right]<len(rid):
        raise ValueError("right seat too small")
    return Context((left,right),cards_to_counts(pool),cards_to_counts(lid),
                   cards_to_counts(rid),cards_to_counts(free_ids),target,free_ids,lid,rid)
