"""Simulator supervision. Hidden labels are extracted separately from inputs."""
from dataclasses import dataclass
import random
from ddz_core.cards import cards_to_counts
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_env.environment import DDZEnv
from ddz_env.baselines import reasonable_action_index
from ddz_data.seeds import SeedManifest
from .constraints import context
from .features import encode

@dataclass(frozen=True)
class Example:
    deal: int
    role: str
    policy: str
    x: tuple
    context: object
    label: tuple

def action_index(obs,rng,policy):
    if policy=="random":
        return rng.randrange(len(obs.legal_actions))
    if obs.phase in (Phase.CALL,Phase.ROB) and policy=="informed":
        # Synthetic hand-dependent bidder, NOT an expert bidding policy.
        h=obs.own_counts
        strength=sum(h[12:])+2*sum(n==4 for n in h[:13])+int(bool(h[13] and h[14]))
        threshold=4 if obs.phase==Phase.CALL else 5
        accept=strength+rng.uniform(-2,2)>=threshold
        kind=(ActionKind.CALL if accept else ActionKind.DECLINE_CALL) if obs.phase==Phase.CALL else (ActionKind.ROB if accept else ActionKind.DECLINE_ROB)
        return next(i for i,a in enumerate(obs.legal_actions) if a.kind==kind)
    return reasonable_action_index(obs,rng)

def generate(run_id,split,games,*,policies=("random","informed"),offset=0):
    if not policies or any(p not in ("random","reasonable","informed") for p in policies):
        raise ValueError("unknown behavior policy")
    start=SeedManifest(run_id).start(split,offset=offset,count=games)
    rows=[]
    finished=truncated=0
    for i in range(games):
        env=DDZEnv(start+i)
        rng=random.Random((start+i)^0xB311EF)
        policy=policies[i%len(policies)]
        local=[]
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation()
            if obs.phase==Phase.PLAY:
                c=context(obs)
                x=encode(obs,c)
                # The ONLY access to other hands is this supervised label.
                label=cards_to_counts(env.engine.state.hands[c.seats[0]])
                role="landlord" if obs.seat==obs.landlord else "farmer"
                local.append(Example(start+i,role,policy,x,c,label))
            env.step(action_index(obs,rng,policy),include_digest=False)
        if env.done and env.engine.state.winner is not None:
            rows.extend(local)
            finished+=1
        else:
            truncated+=1
    if not rows:
        raise RuntimeError("no complete play examples")
    return rows,{"games":games,"complete":finished,"excluded_incomplete":truncated,"observations":len(rows),
                 "split":split,"offset":offset,"policies":list(policies)}
