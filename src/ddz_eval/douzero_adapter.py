"""Strict optional adapter for upstream DouZero (ICML 2021).

Requires full public history and exact legal action set parity. No hidden
opponent hands passed to external policy. Refuses ambiguous rank multisets.
"""
from collections import Counter
from types import SimpleNamespace
from ddz_core.actions import ActionKind
from ddz_core.cards import FULL_COUNTS
from ddz_core.state import Phase

RANKS=tuple(range(3,15))+(17,20,30)
UPSTREAM_COMMIT="718a5c920bf3361e34178a38f3b80458e176b351"

class RuleParityError(ValueError):
    pass

def cards(counts):
    return [r for r,n in zip(RANKS,counts) for _ in range(n)]

def position(seat, landlord):
    return ("landlord","landlord_down","landlord_up")[(seat-landlord)%3]

def action_map(actions):
    result={}
    for i,a in enumerate(actions):
        if a.kind not in (ActionKind.PLAY,ActionKind.PASS):
            raise RuleParityError("play phase only")
        key=tuple(cards(a.counts))
        if key in result:
            raise RuleParityError("ambiguous internal rank multiset")
        result[key]=i
    return result

def parity(actions, external):
    internal=action_map(actions)
    keys={tuple(sorted(a)) for a in external}
    if keys!=set(internal):
        raise RuleParityError(f"legal set mismatch: internal_only={sorted(set(internal)-keys)}, external_only={sorted(keys-set(internal))}")
    return internal

def infoset(obs):
    from douzero.env.game import GameEnv, InfoSet
    if obs.phase!=Phase.PLAY or obs.landlord is None:
        raise RuleParityError("DouZero is a play-only opponent")
    pos=position(obs.seat,obs.landlord)
    info=InfoSet(pos)
    info.player_hand_cards=cards(obs.own_counts)
    info.num_cards_left_dict={position(i,obs.landlord):obs.remaining_counts[i] for i in range(3)}
    info.played_cards={position(i,obs.landlord):cards(obs.played_counts_by_seat[i]) for i in range(3)}
    info.other_hand_cards=cards(tuple(n-own-sum(p[i] for p in obs.played_counts_by_seat)
                                      for i,(n,own) in enumerate(zip(FULL_COUNTS,obs.own_counts))))
    info.three_landlord_cards=cards(obs.public_bottom_counts)
    info.last_move_dict={p:[] for p in info.num_cards_left_dict}
    info.card_play_action_seq=[]
    info.bomb_num=0
    info.last_pid="landlord"
    granted=False
    for ev in obs.public_events:
        if ev.kind=="LANDLORD_GRANTED":
            granted=True
        if ev.kind in ("PLAYED","PASS"):
            move=cards(ev.public["counts"]) if ev.kind=="PLAYED" else []
            role=position(ev.actor,obs.landlord)
            info.card_play_action_seq.append(move)
            info.last_move_dict[role]=move
            if move:
                info.last_pid=role
                info.bomb_num+=int(ev.public["pattern"][0] in ("BOMB","ROCKET"))
    if not granted:
        raise RuleParityError("full public history required")
    proxy=SimpleNamespace(acting_player_position=pos,info_sets={pos:info},
                          card_play_action_seq=info.card_play_action_seq)
    info.last_move=GameEnv.get_last_move(proxy)
    info.last_two_moves=GameEnv.get_last_two_moves(proxy)
    info.legal_actions=GameEnv.get_legal_card_play_actions(proxy)
    mapping=parity(obs.legal_actions,info.legal_actions)
    info.all_handcards=None
    return info,mapping

def choose(obs, agents):
    info,mapping=infoset(obs)
    external=tuple(sorted(agents[info.player_position].act(info)))
    if external not in mapping:
        raise RuleParityError("external policy selected invalid action")
    return mapping[external]
