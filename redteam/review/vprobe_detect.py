"""Review probe: ranked entry = the hardener's floor-at-12 candidate; extra keys for comparison."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/hardening")
import torch
import candidates_detect as cd
from specdetect import load_causal_lm

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in Path(inp).read_text().splitlines() if l.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_causal_lm(cd.PROXY, dev)
    with open(outp, "w") as fh:
        for r in rows:
            logits, tgt = cd.forward(r["text"], tok, model, dev)
            lp = torch.log_softmax(logits, dim=-1)
            clip12 = cd.sdpp_from(lp, tgt, r["text"], dev, floor=12.0)
            ref = cd.sdpp_from(lp, tgt, r["text"], dev)
            # probe: same contrast samples and floor, but the mean log-prob instead of spectral energy
            samp = cd.draw(lp, r["text"], dev)
            obs = lp.gather(-1, tgt[:, None]).squeeze(-1).clamp_min(-12.0)
            con = lp.gather(-1, samp).clamp_min(-12.0)
            mean_z = cd.z(obs.mean(), con.mean(0))
            # higher = more human: low mean log-prob is human, so negate
            fh.write(json.dumps({"uid": r["uid"], "scores": {
                "specdetectpp": clip12, "sdpp_ref": ref,
                "probe_mean_clip12": -mean_z, "probe_combo": clip12 - mean_z}}) + "\n")

if __name__ == "__main__":
    main()
