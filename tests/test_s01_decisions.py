import random
import pytest
torch = pytest.importorskip("torch")
from ddz_env.environment import DDZEnv
from ddz_core.state import Phase
from ddz_models.network import NetworkSpec
from ddz_models.policy import RoleBundle
from ddz_core.actions import ActionKind
from ddz_training.actors import label_samples
from ddz_training.replay_buffer import ReplayBuffer

def test_uniform_mixture_and_replay_metadata():
    obs = DDZEnv(seed=32).current_observation()
    b = RoleBundle(NetworkSpec(hidden=8))
    greedy = b.act(obs, random.Random(1), 0)
    d = b.act(obs, random.Random(1), 0.5, capture_features=True)
    assert d.behavior_probability == pytest.approx(0.5/len(obs.legal_actions) + (0.5 if d.local_index == greedy.local_index else 0))
    assert d.explored == (d.selection_mode == "uniform_exploration")
    samples = label_samples([(d.role,d.observation_features,d.action_features,obs.seat,0,None,None,"test",d.selection_mode,d.behavior_probability)], final_deal=0,truncated=False,reward=(1,1,1),redeal_penalty=1)
    r = ReplayBuffer(10)
    r.add(samples)
    r2 = ReplayBuffer(10)
    r2.load_state_dict(r.state_dict())
    assert r2.sample(1,random.Random(1)) == samples

def test_forced_finish_is_not_exploration():
    b = RoleBundle(NetworkSpec.v2(hidden=8))
    found = False
    for seed in range(10):
        env = DDZEnv(seed)
        rng = random.Random(seed)
        from ddz_env.baselines import reasonable_action_index
        while not env.done:
            obs = env.current_observation()
            if obs.phase == Phase.PLAY and any(a.kind == ActionKind.PLAY and a.counts == obs.own_counts for a in obs.legal_actions):
                d = b.act(obs, rng, 1.0)
                assert d.selection_mode == "forced_finish"
                assert not d.explored and d.behavior_probability == 1
                found = True
                break
            env.step(reasonable_action_index(obs,rng),include_digest=False)
        if found:
            break
    assert found
