import pytest
torch=pytest.importorskip("torch")
from ddz_models.network import NetworkSpec
from ddz_training.trainer import DMCTrainer,TrainConfig
from ddz_eval.league import load_frozen
from ddz_quality.policy_identity import policy_fingerprint
from dataclasses import asdict

@pytest.mark.parametrize("factory",[NetworkSpec.v4,NetworkSpec.v5])
def test_train_and_checkpoint(factory,tmp_path):
    spec=factory(8)
    t=DMCTrainer(TrainConfig(episodes=1,batch_episodes=1,eval_games=1,eval_every=1,
        hidden=8,replay_sample_size=16,history_capacity=0,model_schema=spec.schema,output=str(tmp_path/"run")))
    r=t.train()
    assert r["episodes_seen"]==1
    assert load_frozen(tmp_path/"run"/"best.weights.pt").spec==spec
    identity=policy_fingerprint("a"*64,asdict(spec))
    assert "ddz_hand/fast_partition.py" in identity["manifest"]["source_files"]
