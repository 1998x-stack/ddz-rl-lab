"""Role routing, safe redacted-observation inference, seeded exploration."""
from __future__ import annotations
import random
from dataclasses import dataclass
import torch
from ddz_core.actions import ActionKind
from ddz_core.state import Phase, PlayerObservation
from ddz_env.baselines import reasonable_action_index, reasonable_action_score
from ddz_env.encoding import (encode_action, encode_observation,
                              encode_action_v2, encode_observation_v2,
                              encode_action_v3, encode_observation_v3, encode_action_v4, encode_observation_v4,
                              encode_action_v5, encode_observation_v5)
from .network import CandidateQNetwork, NetworkSpec

ROLES = ("bid", "landlord", "farmer_up", "farmer_down")


from ddz_core.roles import role_for_observation


@dataclass(frozen=True)
class Decision:
    local_index: int
    role: str
    q_value: float
    explored: bool
    observation_features: tuple[float, ...] | None = None
    action_features: tuple[float, ...] | None = None
    selection_mode: str = 'unknown'
    behavior_probability: float | None = None


class RoleBundle:
    def __init__(self, spec: NetworkSpec | None = None, device: str = "cpu"):
        self.spec = spec or NetworkSpec()
        self.device = torch.device(device)
        self.models = {role: CandidateQNetwork(self.spec).to(self.device) for role in ROLES}

    def encode_observation(self, obs: PlayerObservation) -> tuple[float, ...]:
        if self.spec.schema == 'ddz-candidate-mlp-v5-control':
            return encode_observation_v5(obs)
        if self.spec.schema == 'ddz-candidate-mlp-v4-exact':
            return encode_observation_v4(obs)
        if self.spec.schema == 'ddz-candidate-mlp-v3-hand':
            return encode_observation_v3(obs)
        return (encode_observation_v2(obs) if self.spec.schema == "ddz-candidate-mlp-v2"
                else encode_observation(obs))

    def encode_action(self, obs: PlayerObservation, action) -> tuple[float, ...]:
        if self.spec.schema == 'ddz-candidate-mlp-v5-control':
            return encode_action_v5(obs, action)
        if self.spec.schema == 'ddz-candidate-mlp-v4-exact':
            return encode_action_v4(obs, action)
        if self.spec.schema == 'ddz-candidate-mlp-v3-hand':
            return encode_action_v3(obs, action)
        return (encode_action_v2(obs, action) if self.spec.schema == "ddz-candidate-mlp-v2"
                else encode_action(action))

    def act(self, obs: PlayerObservation, rng: random.Random,
            epsilon: float = 0.0, *, capture_features: bool = False) -> Decision:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        if not obs.legal_actions:
            raise ValueError("no legal moves for observation")
        role = role_for_observation(obs)
        model = self.models[role]
        model.eval()
        observation_features = self.encode_observation(obs)
        action_features = [self.encode_action(obs, a) for a in obs.legal_actions]
        state = torch.tensor(observation_features, dtype=torch.float32, device=self.device)
        candidates = torch.tensor(action_features, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            scores = model.score_legal(state, candidates)
        if not bool(torch.isfinite(scores).all()):
            raise FloatingPointError("nonfinite action scores")
        exploratory = rng.random() < epsilon
        mode = 'greedy'
        probability = None
        if self.spec.schema in ("ddz-candidate-mlp-v2", "ddz-candidate-mlp-v3-hand", "ddz-candidate-mlp-v4-exact", "ddz-candidate-mlp-v5-control") and obs.phase == Phase.PLAY:
            actions = obs.legal_actions
            finish = [i for i, action in enumerate(actions)
                      if action.kind == ActionKind.PLAY and action.counts == obs.own_counts]
            if finish:
                idx = max(finish, key=lambda i: float(scores[i]))
                mode, probability = 'forced_finish', 1.0
            elif (obs.landlord is not None and obs.seat != obs.landlord and
                  obs.last_play_seat is not None and obs.last_play_seat != obs.landlord and
                  obs.remaining_counts[obs.landlord] > 2 and
                  any(a.kind == ActionKind.PASS for a in actions)):
                idx = next(i for i, a in enumerate(actions) if a.kind == ActionKind.PASS)
                mode, probability = 'forced_teammate_pass', 1.0
            elif exploratory:
                idx = reasonable_action_index(obs, rng)
                mode = 'heuristic_exploration'
                # Stochastic heuristic mixture has no analytic propensity here.
            else:
                adjusted = [float(score) + .15 * reasonable_action_score(obs, action)
                            for score, action in zip(scores, actions)]
                opponents = [seat for seat in range(3) if seat != obs.seat and
                             (obs.seat == obs.landlord or seat == obs.landlord)]
                urgent = (obs.last_play_seat is not None and
                          any(obs.remaining_counts[seat] <= 2 for seat in opponents))
                playable = [i for i, action in enumerate(actions)
                            if action.kind == ActionKind.PLAY]
                eligible = playable if urgent and playable else range(len(actions))
                idx = max(eligible, key=adjusted.__getitem__)
                mode = 'hybrid_greedy'
                probability = 1.0 if epsilon == 0 else None
        else:
            greedy = int(scores.argmax().item())
            idx = rng.randrange(len(obs.legal_actions)) if exploratory else greedy
            mode = 'uniform_exploration' if exploratory else 'greedy'
            probability = epsilon / len(obs.legal_actions) + (1 - epsilon if idx == greedy else 0)
        if len(obs.legal_actions) == 1:
            probability = 1.0
        return Decision(idx, role, float(scores[idx].item()),
                        mode in ('uniform_exploration', 'heuristic_exploration'),
                        observation_features if capture_features else None,
                        action_features[idx] if capture_features else None,
                        mode, probability)

    def state_dict(self) -> dict:
        return {role: net.state_dict() for role, net in self.models.items()}

    def load_state_dict(self, data: dict) -> None:
        if set(data) != set(ROLES):
            raise ValueError("checkpoint role set mismatch")
        for role in ROLES:
            self.models[role].load_state_dict(data[role], strict=True)
