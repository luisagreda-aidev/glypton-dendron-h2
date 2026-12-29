"""Interactive local CLI for Glypton-Dendron-H2 v3 + live Phase-2 0-BP continual learning."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import torch

from .model import GlyptonDualBackboneV2, ModelCfg
from .phase2 import Phase2BankV2
from .tokenizer import ByteBpeTokenizer


def load_dual_checkpoint(dual_path: Path, device: torch.device):
    raw = torch.load(dual_path, map_location=device, weights_only=False)
    cfg_d = dict(raw["cfg"])
    if "delays" in cfg_d:
        cfg_d["delays"] = tuple(cfg_d["delays"])
    if "global_attn_layers" in cfg_d:
        cfg_d["global_attn_layers"] = tuple(cfg_d["global_attn_layers"])
    cfg = ModelCfg(**cfg_d)
    base = GlyptonDualBackboneV2(cfg).to(device)
    sd_key = next(k for k in raw.keys() if k.endswith("state_dict"))
    base.load_state_dict(raw[sd_key], strict=True)
    base.eval()
    bank = Phase2BankV2(cfg.width, cfg.vocab_size, device)
    bank.mu_h = raw["mu_h"].to(device)
    bank.mu_e = raw["mu_e"].to(device)
    bank.sig_h = float(raw["sig_h"])
    bank.sig_e = float(raw["sig_e"])
    bank.comps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in c.items()} for c in raw.get("phase2_comps", [])]
    return base, bank, Phase2BankV2(cfg.width, cfg.vocab_size, device), sd_key


def main() -> None:
    ap = argparse.ArgumentParser(description="Glypton-Dendron-H2 v3 Local Interactive CLI")
    ap.add_argument("--dual", type=Path, required=True, help="Path to dual checkpoint (.pt)")
    ap.add_argument("--bpe", type=Path, required=True, help="Path to bpe_2048.json")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.30)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tok = ByteBpeTokenizer(args.bpe)
    base, bank, empty_bank, sd_key = load_dual_checkpoint(args.dual, device)
    sha0 = base.weights_sha256()
    print(f"Glypton-Dendron-H2 v3 ({device}) loaded in {time.perf_counter()-t0:.2f}s | params={base.param_count():,} | comps={len(bank.comps)} | base_sha={sha0[:12]}")
    print("Commands: /continuar <text> | /razonar <text> | /aprender <fact> | /estado | /guardar <path> | /salir")

    turn = 0
    while True:
        try:
            u = input("\nTu> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u or u == "/salir":
            break
        if u == "/estado":
            print(f"  Dendron layers: {base.dendron_layers()} | Global KV layers: {base.kv_cache_layers()} (0.25x KV) | Phase-2 comps: {len(bank.comps)} | base_immutable={base.weights_sha256()==sha0}")
            continue
        if u.startswith("/aprender "):
            fact = u[len("/aprender ") :].strip()
            t1 = time.perf_counter()
            rep = bank.learn_docs(base, [tok.encode_doc(fact)], passes=5, max_tokens=2048)
            print(f"  [Phase-2 0-BP in {time.perf_counter()-t1:.2f}s] {rep}")
            continue
        if u.startswith("/guardar "):
            out_p = Path(u[len("/guardar ") :].strip())
            torch.save({
                "cfg": base.cfg.__dict__,
                sd_key: {k: v.detach().cpu() for k, v in base.state_dict().items()},
                "phase2_comps": [{k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in c.items()} for c in bank.comps],
                "mu_h": bank.mu_h.detach().cpu(),
                "mu_e": bank.mu_e.detach().cpu(),
                "sig_h": bank.sig_h,
                "sig_e": bank.sig_e,
            }, out_p)
            print(f"  Saved dual checkpoint -> {out_p}")
            continue
        turn += 1
        if u.startswith("/continuar "):
            print("Glypton>", bank.generate(base, tok, u[len("/continuar ") :].strip(), max_new=args.max_new, temp=args.temp, seed=100 + turn))
        elif u.startswith("/razonar "):
            print("Glypton>", bank.generate(base, tok, u[len("/razonar ") :].strip(), max_new=24, temp=0.05, seed=100 + turn))
        else:
            print("Glypton>", bank.generate(base, tok, f"<USER> {u}\n<ASST>", max_new=args.max_new, temp=args.temp, seed=100 + turn))


if __name__ == "__main__":
    main()
