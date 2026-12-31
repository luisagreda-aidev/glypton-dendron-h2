"""Phase-2 Zero-Backprop (0-BP, 0-W^T) Base-Immutable Continual Compartmentalization Bank."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from .model import GlyptonDualBackboneV2, dendron_dcaap
from .tokenizer import ByteBpeTokenizer


class Phase2BankV2:
    """
    Context-free 0-BP continual learning overlay for a cryptographically frozen Phase-1 backbone.
    Learns new domains via apical surprise-triggered compartment sprouting and local 3-factor
    outer-product plasticity with sustained dendritic plateau gating (plateau_decay=0.85).
    """

    def __init__(self, width: int, vocab_size: int, dev: torch.device):
        self.width, self.vocab_size, self.feat_dim, self.dev = width, vocab_size, 2 * width + 1, dev
        self.tau_gate, self.tau_sprout, self.tau_branch, self.max_branches = 0.36, 0.40, 0.66, 8
        self.surprise_thresh, self.eta_local, self.wd, self.stiffness = 1.25, 1.65, 2e-4, 0.005
        self.ema_decay, self.plateau_decay, self.min_ctx, self.gain = 0.88, 0.85, 3, 2.6
        self.max_comps, self.max_per_stream = 48, 6
        self.mu_h = torch.zeros(width, device=dev)
        self.mu_e = torch.zeros(width, device=dev)
        self.sig_h, self.sig_e = 0.25, 0.25
        self.comps: List[Dict] = []

    @torch.no_grad()
    def calibrate(self, base: GlyptonDualBackboneV2, tok_arr: np.ndarray, max_toks: int = 24_576) -> None:
        base.eval()
        sh = torch.zeros(self.width, device=self.dev, dtype=torch.float64)
        se = torch.zeros(self.width, device=self.dev, dtype=torch.float64)
        cnt, hs, es = 0, [], []
        for c in range(min(max_toks // 256, max(1, (len(tok_arr) - 1) // 256))):
            inp = torch.tensor(tok_arr[c * 256 : (c + 1) * 256], dtype=torch.long, device=self.dev).unsqueeze(0)
            _, h = base(inp, return_hidden=True)
            e = base.embed(inp)
            hf, ef = h[0].float(), e[0].float()
            sh += hf.double().sum(0)
            se += ef.double().sum(0)
            cnt += hf.shape[0]
            hs.append(hf)
            es.append(ef)
        self.mu_h, self.mu_e = (sh / max(1, cnt)).float(), (se / max(1, cnt)).float()
        sqh, sqe, ne = 0.0, 0.0, 0
        for hf, ef in zip(hs, es):
            he, ee = hf[0].clone(), ef[0].clone()
            for t in range(1, hf.shape[0]):
                he = self.ema_decay * he + (1.0 - self.ema_decay) * hf[t]
                ee = self.ema_decay * ee + (1.0 - self.ema_decay) * ef[t]
                if t + 1 >= self.min_ctx:
                    sqh += float((he - self.mu_h).pow(2).sum().item())
                    sqe += float((ee - self.mu_e).pow(2).sum().item())
                    ne += 1
        self.sig_h = max(0.20, math.sqrt(sqh / max(1, ne)))
        self.sig_e = max(0.20, math.sqrt(sqe / max(1, ne)))

    @torch.no_grad()
    def _apical(self, hf: torch.Tensor, ef: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        he, ee = torch.empty_like(hf), torch.empty_like(ef)
        hc, ec = hf[0], ef[0]
        he[0], ee[0] = hc, ec
        for t in range(1, hf.shape[0]):
            hc = self.ema_decay * hc + (1.0 - self.ema_decay) * hf[t]
            ec = self.ema_decay * ec + (1.0 - self.ema_decay) * ef[t]
            he[t], ee[t] = hc, ec
        dh, de = he - self.mu_h, ee - self.mu_e
        ih = torch.rsqrt(dh.pow(2).sum(-1, keepdim=True) + max(0.15, 0.75 * self.sig_h) ** 2)
        ie = torch.rsqrt(de.pow(2).sum(-1, keepdim=True) + max(0.15, 0.75 * self.sig_e) ** 2)
        ap = torch.cat([0.65 * dh * ih, 0.76 * de * ie], dim=-1)
        hh = hf * torch.rsqrt(hf.pow(2).sum(-1, keepdim=True) + 1e-5)
        return ap, hh

    @torch.no_grad()
    def _psi(self, comp: Dict, hh: torch.Tensor) -> torch.Tensor:
        return torch.cat([hh, dendron_dcaap(1.5 * hh * comp["signs"]), torch.full(hh.shape[:-1] + (1,), 0.5, device=self.dev)], dim=-1)

    @torch.no_grad()
    def learn_docs(self, base: GlyptonDualBackboneV2, docs_tok: List[List[int]], passes: int = 4, max_tokens: int = 24_000) -> Dict:
        sha0 = base.weights_sha256()
        toks, sprouts, branches_added, touched = 0, 0, 0, set()
        stream_comps: List[int] = []
        for _ in range(passes):
            for seq in docs_tok:
                if toks >= max_tokens or len(seq) < 6:
                    continue
                seq = seq[:256]
                inp = torch.tensor(seq[:-1], dtype=torch.long, device=self.dev).unsqueeze(0)
                tgts = seq[1:]
                bl, h = base(inp, return_hidden=True)
                emb = base.embed(inp)
                bl, hf, ef = bl[0].float(), h[0].float(), emb[0].float()
                ap_seq, hh_seq = self._apical(hf, ef)
                surp = F.cross_entropy(bl, torch.tensor(tgts, device=self.dev), reduction="none")
                doc_sp, streak, ssum, doc_c = False, 0, 0.0, None
                for t in range(len(tgts)):
                    if toks >= max_tokens:
                        break
                    if t + 1 >= self.min_ctx:
                        ap_t = ap_seq[t]
                        ap_norm = float(ap_t.norm().item())
                        bi, bs = None, -1.0
                        for idx, c in enumerate(self.comps):
                            s = float((c["branches"] @ ap_t).max().item())
                            if s > bs:
                                bs, bi = s, idx
                        if bi is None or bs < self.tau_sprout:
                            streak += 1
                            ssum += float(surp[t].item())
                        else:
                            streak, ssum = 0, 0.0

                        chosen, gate = None, 0.0
                        if bi is not None and self.comps[bi]["age"] == 0 and bs >= self.tau_gate:
                            chosen, doc_c = bi, bi
                            gate = max(0.55, min(1.0, ((bs - self.tau_gate) / (1.0 - self.tau_gate)) * self.gain))
                            if bs < self.tau_branch and ap_norm >= 0.45 and self.comps[bi]["branches"].shape[0] < self.max_branches:
                                self.comps[bi]["branches"] = torch.cat([self.comps[bi]["branches"], (ap_t / (ap_norm + 1e-6)).unsqueeze(0)], dim=0)
                                branches_added += 1
                        elif (not doc_sp) and sprouts < self.max_per_stream and ap_norm >= 0.45 and streak >= (1 if not self.comps else 6) and (ssum / max(1, streak)) > self.surprise_thresh and len(self.comps) < self.max_comps:
                            cid = len(self.comps)
                            g = torch.Generator(device=self.dev).manual_seed(6502000 + cid * 7919)
                            signs = torch.where(torch.rand(self.width, generator=g, device=self.dev) > 0.5, 1.0, -1.0)
                            self.comps.append({"branches": (ap_t / (ap_norm + 1e-6)).unsqueeze(0), "signs": signs, "U": torch.zeros(self.vocab_size, self.feat_dim, device=self.dev), "updates": 0, "age": 0})
                            chosen, gate, doc_sp, doc_c = cid, 1.0, True, cid
                            sprouts += 1
                            stream_comps.append(cid)
                        elif bi is not None and bs >= self.tau_sprout:
                            chosen, doc_c = bi, bi
                            gate = max(0.45, min(1.0, ((bs - self.tau_gate) / (1.0 - self.tau_gate)) * self.gain))
                        elif doc_c is not None and self.comps[doc_c]["age"] == 0:
                            chosen, gate = doc_c, 0.78
                        elif stream_comps and ap_norm >= 0.45 and float(surp[t].item()) > self.surprise_thresh:
                            best_sc = max(stream_comps, key=lambda idx: float((self.comps[idx]["branches"] @ ap_t).max().item()))
                            chosen, gate, doc_c = best_sc, 0.75, best_sc

                        if chosen is not None and gate > 0:
                            c = self.comps[chosen]
                            psi = self._psi(c, hh_seq[t])
                            pr = F.softmax(bl[t] + gate * (c["U"] @ psi), dim=-1)
                            err = -pr
                            err[tgts[t]] += 1.0
                            lr_e = max(1e-5, self.eta_local / (1.0 + self.stiffness * c["age"]))
                            c["U"].mul_(max(0.95, 1.0 - self.wd * lr_e)).add_(torch.outer(err, psi), alpha=(lr_e * gate) / (0.5 + float((psi * psi).sum().item())))
                            c["updates"] += 1
                            touched.add(chosen)
                    toks += 1
        for cid in touched:
            if self.comps[cid]["updates"] >= 60:
                self.comps[cid]["age"] += 2000
        assert base.weights_sha256() == sha0, "Phase-1 base weights were mutated!"
        return {"sprouts": sprouts, "branches_added": branches_added, "total_comps": len(self.comps), "base_immutable": True}

    @torch.no_grad()
    def forward_combined(self, base: GlyptonDualBackboneV2, seq_ids: List[int]) -> torch.Tensor:
        inp = torch.tensor(seq_ids, dtype=torch.long, device=self.dev).unsqueeze(0)
        bl, h = base(inp, return_hidden=True)
        emb = base.embed(inp)
        lg = bl[0].float()
        if not self.comps:
            return lg
        ap, hh = self._apical(h[0].float(), emb[0].float())
        brs, owners = [], []
        for idx, c in enumerate(self.comps):
            brs.append(c["branches"])
            owners.extend([idx] * c["branches"].shape[0])
        sims = ap @ torch.cat(brs, dim=0).T
        bvals, bcols = sims.max(dim=-1)
        latched_comp: Optional[int] = None
        plateau_g: float = 0.0
        for t in range(lg.shape[0]):
            w = min(1.0, (t + 1) / self.min_ctx)
            s = float(bvals[t].item())
            cid = owners[int(bcols[t].item())]
            if s > self.tau_gate:
                g_raw = min(1.0, ((s - self.tau_gate) / (1.0 - self.tau_gate)) * self.gain) * w
                if latched_comp == cid:
                    plateau_g = max(g_raw, self.plateau_decay * plateau_g)
                else:
                    latched_comp, plateau_g = cid, g_raw
            else:
                plateau_g *= self.plateau_decay
                if plateau_g < 0.15:
                    plateau_g, latched_comp = 0.0, None
            if latched_comp is not None and plateau_g > 0.0:
                c = self.comps[latched_comp]
                lg[t] = lg[t] + plateau_g * (c["U"] @ self._psi(c, hh[t]))
        return lg

    @torch.no_grad()
    def eval_docs_bpb(self, base: GlyptonDualBackboneV2, docs_tok: List[List[int]], tok: ByteBpeTokenizer, max_tokens: int = 16_384) -> float:
        nats, nbytes, nt = 0.0, 0, 0
        for seq in docs_tok:
            if nt >= max_tokens or len(seq) < 2:
                continue
            seq = seq[:256]
            lg = self.forward_combined(base, seq[:-1])
            tgts = seq[1:]
            nats += float(F.cross_entropy(lg, torch.tensor(tgts, device=self.dev), reduction="sum").item())
            nbytes += int(tok.token_byte_lens[tgts].sum())
            nt += len(tgts)
        return (nats / math.log(2.0)) / max(1, nbytes)

    @torch.no_grad()
    def generate(
        self,
        base: GlyptonDualBackboneV2,
        tok: ByteBpeTokenizer,
        prompt: str,
        max_new: int = 56,
        temp: float = 0.35,
        top_k: int = 24,
        rep_pen: float = 1.18,
        seed: int = 42,
    ) -> str:
        ids = tok.encode_doc(prompt, add_bos=True, add_eos=False)
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        out: List[int] = []
        for _ in range(max_new):
            lg = self.forward_combined(base, ids[-1024:])[-1].clone()
            if not torch.isfinite(lg).all():
                return "[NON-FINITE LOGITS ABORTED]"
            if rep_pen > 1.0 and len(ids) > 1:
                for prev in set(ids[-32:]):
                    lg[prev] = lg[prev] / rep_pen if lg[prev] > 0 else lg[prev] * rep_pen
            if temp <= 1e-4:
                nxt = int(lg.argmax().item())
            else:
                vals, idxs = torch.topk(lg / temp, min(top_k, lg.numel()))
                probs = F.softmax(vals, -1)
                if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0:
                    return "[INVALID PROBS ABORTED]"
                nxt = int(idxs[int(torch.multinomial(probs, 1, generator=gen).item())].item())
            if nxt == tok.eos_id:
                break
            ids.append(nxt)
            out.append(nxt)
        return tok.decode(out)


class Phase2BankV3(Phase2BankV2):
    """
    Margin- and Background-Calibrated Phase-2 Zero-Backprop Continual Learning Bank.
    Addresses Paper II Limitation #4 (sporadic false latches on open-domain/narrative prompts):
      1. Stores a lightweight apical calibration sketch (`bg_ap_bank`) from the Phase-1 background.
      2. Computes per-compartment background p99.5 similarity `bg_floor[cid]` so each compartment's
         entry threshold adapts to its true separation from general language (`max(tau_gate, bg_floor + bg_margin)`).
      3. Applies 2-token hysteresis confirmation (`confirm_streak`) before initial latch while preserving
         full sustained plateau recall (`tau_sustain`, `plateau_decay=0.85`) once latched on a real domain.
    """

    def __init__(
        self,
        width: int,
        vocab_size: int,
        dev: torch.device,
        bg_quantile: float = 0.995,
        bg_margin: float = 0.04,
        confirm_streak: int = 2,
        sustain_delta: float = 0.05,
        max_bg_samples: int = 2048,
    ):
        super().__init__(width, vocab_size, dev)
        self.bg_quantile = float(bg_quantile)
        self.bg_margin = float(bg_margin)
        self.confirm_streak = int(confirm_streak)
        self.sustain_delta = float(sustain_delta)
        self.max_bg_samples = int(max_bg_samples)
        self.bg_ap_bank: Optional[torch.Tensor] = None  # (N_bg, 2*width)
        self.last_telemetry: Dict[str, int] = {"latched_tokens": 0, "blocked_single_spikes": 0}

    @torch.no_grad()
    def calibrate(self, base: GlyptonDualBackboneV2, tok_arr: np.ndarray, max_toks: int = 24_576) -> None:
        super().calibrate(base, tok_arr, max_toks=max_toks)
        base.eval()
        aps = []
        n_chunks = min(max_toks // 256, max(1, (len(tok_arr) - 1) // 256))
        for c in range(n_chunks):
            inp = torch.tensor(tok_arr[c * 256 : (c + 1) * 256], dtype=torch.long, device=self.dev).unsqueeze(0)
            _, h = base(inp, return_hidden=True)
            e = base.embed(inp)
            ap, _ = self._apical(h[0].float(), e[0].float())
            if ap.shape[0] > self.min_ctx:
                aps.append(ap[self.min_ctx :])
        if aps:
            cat = torch.cat(aps, dim=0)
            if cat.shape[0] > self.max_bg_samples:
                stride = max(1, cat.shape[0] // self.max_bg_samples)
                cat = cat[::stride][: self.max_bg_samples]
            self.bg_ap_bank = cat.contiguous()
        self._refresh_bg_floors()

    @torch.no_grad()
    def _refresh_bg_floors(self) -> None:
        for c in self.comps:
            if self.bg_ap_bank is not None and self.bg_ap_bank.shape[0] >= 16:
                bg_sims = (self.bg_ap_bank @ c["branches"].T).max(dim=-1).values
                q_val = float(torch.quantile(bg_sims, self.bg_quantile).item())
                c["tau_enter"] = min(0.92, max(self.tau_gate, q_val + self.bg_margin))
                c["tau_sustain"] = max(self.tau_gate, c["tau_enter"] - self.sustain_delta)
                c["bg_p995"] = q_val
            else:
                c["tau_enter"] = self.tau_gate
                c["tau_sustain"] = self.tau_gate
                c["bg_p995"] = 0.0

    @torch.no_grad()
    def learn_docs(self, base: GlyptonDualBackboneV2, docs_tok: List[List[int]], passes: int = 4, max_tokens: int = 24_000) -> Dict:
        rep = super().learn_docs(base, docs_tok, passes=passes, max_tokens=max_tokens)
        self._refresh_bg_floors()
        rep["calibrated_floors"] = [round(float(c.get("tau_enter", self.tau_gate)), 4) for c in self.comps]
        return rep

    @torch.no_grad()
    def forward_combined(self, base: GlyptonDualBackboneV2, seq_ids: List[int]) -> torch.Tensor:
        inp = torch.tensor(seq_ids, dtype=torch.long, device=self.dev).unsqueeze(0)
        bl, h = base(inp, return_hidden=True)
        emb = base.embed(inp)
        lg = bl[0].float()
        self.last_telemetry = {"latched_tokens": 0, "blocked_single_spikes": 0}
        if not self.comps:
            return lg
        ap, hh = self._apical(h[0].float(), emb[0].float())
        brs, owners = [], []
        for idx, c in enumerate(self.comps):
            brs.append(c["branches"])
            owners.extend([idx] * c["branches"].shape[0])
        sims = ap @ torch.cat(brs, dim=0).T
        bvals, bcols = sims.max(dim=-1)

        latched_comp: Optional[int] = None
        plateau_g: float = 0.0
        cand_comp: Optional[int] = None
        cand_streak: int = 0

        for t in range(lg.shape[0]):
            w = min(1.0, (t + 1) / self.min_ctx)
            s = float(bvals[t].item())
            cid = owners[int(bcols[t].item())]
            c_obj = self.comps[cid]
            tau_enter = float(c_obj.get("tau_enter", self.tau_gate))
            tau_sustain = float(c_obj.get("tau_sustain", self.tau_gate))

            if latched_comp == cid and s > tau_sustain:
                g_raw = min(1.0, ((s - tau_sustain) / max(1e-4, 1.0 - tau_sustain)) * self.gain) * w
                plateau_g = max(g_raw, self.plateau_decay * plateau_g)
                cand_comp, cand_streak = cid, self.confirm_streak
            elif s > tau_enter:
                if cand_comp == cid:
                    cand_streak += 1
                else:
                    cand_comp, cand_streak = cid, 1
                if cand_streak >= self.confirm_streak:
                    g_raw = min(1.0, ((s - tau_enter) / max(1e-4, 1.0 - tau_enter)) * self.gain) * w
                    latched_comp, plateau_g = cid, g_raw
                else:
                    self.last_telemetry["blocked_single_spikes"] += 1
                    plateau_g *= self.plateau_decay
                    if plateau_g < 0.15:
                        plateau_g, latched_comp = 0.0, None
            else:
                cand_comp, cand_streak = None, 0
                plateau_g *= self.plateau_decay
                if plateau_g < 0.15:
                    plateau_g, latched_comp = 0.0, None

            if latched_comp is not None and plateau_g > 0.0:
                self.last_telemetry["latched_tokens"] += 1
                c_act = self.comps[latched_comp]
                lg[t] = lg[t] + plateau_g * (c_act["U"] @ self._psi(c_act, hh[t]))
        return lg
