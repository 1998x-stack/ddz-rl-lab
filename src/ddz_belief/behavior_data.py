"""Versioned synthetic behavior traces for offline sequence learning only."""
import gzip
import json
import os
from ddz_belief.likelihood import FEATURES

SCHEMA="ddz-frozen-behavior-v1"

def decision_record(obs,name,idx,greedy,epsilon):
    n=len(obs.legal_actions)
    if not n or not 0<=idx<n or not 0<=greedy<n or not 0<=epsilon<=1:
        raise ValueError("invalid decision")
    return {"step":obs.step_index,"deal_index":obs.deal_index,"seat":obs.seat,
            "policy":name,"phase":obs.phase.value,"hand":obs.own_counts,
            "remaining":obs.remaining_counts,"landlord":obs.landlord,
            "first_bidder":obs.first_bidder,"public_bottom":obs.public_bottom_counts,
            "played_by_seat":obs.played_counts_by_seat,"last_seat":obs.last_play_seat,
            "last_pattern":obs.last_play.key if obs.last_play else None,
            "legal":[a.to_dict() for a in obs.legal_actions],"chosen_index":idx,
            "greedy_index":greedy,"behavior_probability":epsilon/n+(1-epsilon if idx==greedy else 0.)}

def write_dataset(path,games,provenance,epsilon):
    # Exclusive create and restrictive file permissions; generated truth is offline only.
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"wb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as compressed:
            def emit(item):
                compressed.write((json.dumps(item,separators=(",",":"))+"\n").encode())
            emit({"schema":SCHEMA,"kind":"manifest","split":"train","feature_names":FEATURES,
                  "policy_sha256":provenance,"epsilon":epsilon,"games":len(games),
                  "note":"Synthetic simulator training records; do not expose seed, cross-seat hands or policy identity to deployed predictor."})
            for game in games:
                emit({"kind":"game",**game})
