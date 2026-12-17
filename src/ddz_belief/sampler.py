"""Bridge a public-observation posterior to offline hypothetical worlds.

Only the orchestrator sees GameEngine. Predictor receives the public actor
observation. Never use sampled worlds as policy observations of the true game.
"""
from .constraints import context
from .distribution import Belief
from .behavior_posterior import Posterior
from ddz_core.state import Phase

def prepare_sampler(engine,predictor=None):
    if engine.state.phase!=Phase.PLAY:
        raise ValueError("play phase only")
    seat=engine.state.current_seat
    obs=engine.observe(seat)
    expected=context(obs)
    posterior=Belief(expected) if predictor is None else predictor(obs)
    if not isinstance(posterior,(Belief,Posterior)) or posterior.context!=expected:
        raise ValueError("posterior must match acting player's public constraints")
    def sample(rng):
        world=engine.clone()
        for s,hand in posterior.sample_hands(rng).items():
            world.state.hands[s]=hand
        world.assert_invariants()
        if world.observe(seat)!=obs:
            raise AssertionError("changed actor observation")
        return world
    return sample
