import random
import pytest
torch=pytest.importorskip("torch")
from ddz_env.environment import DDZEnv
from ddz_models.network import NetworkSpec
from ddz_models.policy import RoleBundle
from ddz_training.trainer import DMCTrainer, TrainConfig
from ddz_eval.league import load_frozen
from ddz_quality.policy_identity import policy_fingerprint
from dataclasses import asdict

def test_hand_model_training_and_reload(tmp_path):
    spec=NetworkSpec.v3(8)
    b=RoleBundle(spec)
    obs=DDZEnv(11).current_observation()
    d=b.act(obs,random.Random(1),capture_features=True)
    assert len(d.observation_features)==spec.state_dim
    assert len(d.action_features)==spec.action_dim
    fp=policy_fingerprint("a"*64,asdict(spec))
    assert "ddz_hand/features.py" in fp["manifest"]["source_files"]
    t=DMCTrainer(TrainConfig(episodes=1,batch_episodes=1,eval_games=1,eval_every=1,
        hidden=8,replay_sample_size=16,history_capacity=0,model_schema=spec.schema,
        output=str(tmp_path/"run")))
    r=t.train()
    assert r["episodes_seen"]==1 and r["updates"]==1
    loaded=load_frozen(tmp_path/"run"/"best.weights.pt")
    assert loaded.spec==spec


def test_ablation_cli_smoke(tmp_path):
    import subprocess, sys, json
    from pathlib import Path
    script=Path(__file__).resolve().parents[1]/"scripts"/"s01_ablation.py"
    out=tmp_path/"ablation"
    subprocess.run([sys.executable,str(script),"--output",str(out),"--episodes","1","--deals","2","--hidden","8"],check=True,timeout=180)
    report=json.loads((out/"report.json").read_text())
    assert set(report["results"])=={"v2","hand"}
    assert report["split"]=="development"
    assert all(v["training_metrics"]["episodes_seen"]==1 for v in report["results"].values())
    assert all(v["checkpoint_sha256"] for v in report["results"].values())
