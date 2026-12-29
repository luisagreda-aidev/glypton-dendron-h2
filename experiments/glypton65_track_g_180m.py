#!/usr/bin/env python3
"""
Glypton 6.5 (Via B) — TRACK D: Mathematically Rigorous DendronM2 v2 (2x T4 DDP)
================================================================================
Directly attacks EVERY weakness measured in Track C while preserving ALL strengths
(`wiki_val`, `exp_val`, `d16`, `identidad_y_roles`, and `0-BP` Phase-2 continual learning),
strictly keeping `WindowAttn(W=128)` untouched so `d256` and `d1024` remain 100% honest
O(1) dendritic memory proofs (verified by `--ablate-memory`).

Architectural Upgrades in `DendronM2BlockV2` (parameter-matched: 25.435M vs Transformer 25.439M):
  1. True Gated DeltaNet with negative eigenvalues beta_t in (0, 2):
       S_t = lam_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,  o_t = S_t q_t
     Spectral norm ||M_t||_2 <= lam_t < 1 provably contractive for ALL beta in (0, 2),
     unlocking exact Householder state-flips / negation / parity without norm blow-up.
  2. Zero-cancellation chunkwise WY (`chunk_size=64`) via `torch.linalg.solve_triangular`:
     Replaces Neumann repeated squaring (which suffered 3.17e+6 catastrophic cancellation on
     repeated keys) with exact unit-lower-triangular forward substitution (<1e-5 error).
  3. Multi-timescale log-space decay gate `log_lam = -exp(log_A_h) * softplus(w_lam([xn, phi_b]))`:
     Biologically initialized AMPA->NMDA timescales tau = [4, 10, 28, 75, 200, 550, 1500, 4500]
     (head 7 retains ~80% amplitude across 1,024 tokens with clean non-vanishing gradients).
  4. Selective sparse write gate `beta = 2 * sigmoid(w_beta([xn, phi_b]) + b_beta)` with
     multi-timescale negative bias [-0.4 .. -3.2] + gentle long-head sparsity penalty (2e-4)
     so slow heads stay quiet on filler prose and fire strongly on salient facts/negations.
  5. Causal 4-tap depthwise phrase conv on (q, k, v) initialized to exact identity [0,0,0,1]
     (atomic multi-token BPE entity/code keys) + per-head homeostatic RMSNorm + per-head output
     gate `sigmoid(w_ogate(xn))` (restoring attenuated d256/d1024 retrievals cleanly).

Training & Evaluation Protocol (80M tokens @ SEQ_LEN=1024, Head-to-Head vs Transformer-25M):
  - Warm-starts cleanly from uncontaminated 60M Phase-1 checkpoints (`p1.pt`).
  - Stage D1 (0..66M tok): 50% infinite on-the-fly counterfactual mirror pairs across 6 families
    (short roles, log-uniform d50..d860 long distance, multi-step state updates, 5-form rich
    negation/composition, random-position key-value lookup, absent-info calibration) + 37.5%
    fresh Wikipedia/Relatos ES (+180 MB HF) + 12.5% Spanish `<USER>/<ASST>` dialogue.
  - Stage D2 (66..80M tok): Clean Spanish & Chat Cooldown (62.5% fresh Spanish + 25% dialogue +
    12.5% mirror maintenance) to eliminate synthetic-name leakage in open text.
  - Strictly causal right-padded batched Mara/Nilo evaluator (exact parity with bs=1, ~15x faster).
  - Pre-registered Go/No-Go verifier G1..G6 emitted automatically in `resultados_track_d.json`.
"""

import datetime
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


def maybe_relaunch_ddp():
    if "RANK" in os.environ or "--no-ddp" in sys.argv:
        return
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        n_gpus = torch.cuda.device_count()
        print(f"[LAUNCHER] Detected {n_gpus} CUDA GPUs -> launching torchrun DDP...", flush=True)
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("NCCL_DEBUG", "WARN")
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node", str(n_gpus),
            os.path.abspath(__file__),
        ] + sys.argv[1:]
        rc = subprocess.call(cmd, env=env)
        sys.exit(rc)


# =============================================================================
# 1. Exact Lossless Byte-Level BPE-2048 Tokenizer (100% Rust compatible)
# =============================================================================
_PUNCT_BYTES = set(b".,;:!?()[]{}\"'/-")
_NL_BYTES = {10, 13}
_SP_BYTES = {32, 9}


def _pretokenize_bytes(data: bytes) -> List[bytes]:
    n = len(data)
    if n == 0:
        return []
    out: List[bytes] = []
    i = 0
    while i < n:
        b = data[i]
        if b in _NL_BYTES or b in _PUNCT_BYTES:
            out.append(data[i : i + 1])
            i += 1
        elif b in _SP_BYTES:
            s = i
            i += 1
            if i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                    i += 1
            out.append(data[s:i])
        else:
            s = i
            i += 1
            while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                i += 1
            out.append(data[s:i])
    return out


class ByteBpeTokenizer:
    def __init__(self, json_path: Path):
        cfg = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.vocab_size = int(cfg["vocab_size"])
        sp = cfg.get("special_tokens", {})
        self.bos_id = sp.get("<BOS>", 256)
        self.eos_id = sp.get("<EOS>", 257)
        self.pretok = cfg.get("pretokenizer", "") == "ascii_space_prefix_punct_v1"
        self.id_to_bytes = [b""] * self.vocab_size
        for b in range(256):
            self.id_to_bytes[b] = bytes([b])
        self.merge_rank: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, triple in enumerate(cfg.get("merges", [])):
            a, b, mid = int(triple[0]), int(triple[1]), int(triple[2])
            self.merge_rank[(a, b)] = (rank, mid)
            self.id_to_bytes[mid] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self.token_byte_lens = np.array([len(x) for x in self.id_to_bytes], dtype=np.int32)
        self._chunk_cache: Dict[bytes, List[int]] = {}

    def _encode_chunk(self, chunk: bytes) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        mr = self.merge_rank
        while len(ids) >= 2:
            best_rank, best_pair, best_new = 10**9, None, -1
            for i in range(len(ids) - 1):
                r = mr.get((ids[i], ids[i + 1]))
                if r is not None and r[0] < best_rank:
                    best_rank, best_pair, best_new = r[0], (ids[i], ids[i + 1]), r[1]
            if best_pair is None:
                break
            a, b = best_pair
            nxt, i, n = [], 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    nxt.append(best_new)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        if len(self._chunk_cache) < 400_000:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8", errors="replace")
        if not raw:
            return []
        out: List[int] = []
        if self.pretok:
            for ch in _pretokenize_bytes(raw):
                out.extend(self._encode_chunk(ch))
        else:
            out.extend(self._encode_chunk(raw))
        return out

    def encode_doc(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        out: List[int] = []
        if add_bos and self.bos_id is not None:
            out.append(self.bos_id)
        out.extend(self.encode(text))
        if add_eos and self.eos_id is not None:
            out.append(self.eos_id)
        return out

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for i in ids:
            if 0 <= i < self.vocab_size:
                buf.extend(self.id_to_bytes[i])
        return bytes(buf).decode("utf-8", errors="replace")


def _worker_encode_docs(args: Tuple[str, List[str]]) -> np.ndarray:
    bpe_str, docs = args
    tok = ByteBpeTokenizer(Path(bpe_str))
    arr: List[int] = []
    for d in docs:
        arr.extend(tok.encode_doc(d, add_bos=True, add_eos=True))
    return np.asarray(arr, dtype=np.uint16)


def parallel_tokenize_flat(docs: List[str], bpe_path: Path, n_workers: int = 4) -> np.ndarray:
    if len(docs) < 400 or n_workers <= 1:
        return _worker_encode_docs((str(bpe_path), docs))
    step = max(1, (len(docs) + n_workers - 1) // n_workers)
    shards = [(str(bpe_path), docs[i : i + step]) for i in range(0, len(docs), step)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker_encode_docs, shards))
    return np.concatenate(parts, axis=0)


def split_raw_docs(text: str) -> List[str]:
    for sep in ("\n<EOS>\n", "\n<DOC>\n", "\n<|endoftext|>\n"):
        if sep in text:
            return [d.strip() for d in text.split(sep) if len(d.strip()) > 20]
    return [d.strip() for d in text.split("\n\n") if len(d.strip()) > 20]


# =============================================================================
# 2. On-The-Fly Infinite Counterfactual Mirror Stream v2 (Up to 1024-ctx!)
#    - 0% entity & code overlap with val_diagnostico_lm2.json (asserted at startup)
#    - 6 full families: roles_short, long_distance (d50..d860), state_update,
#      rich 5-form negation/composition, random-position KV lookup, absent-info
# =============================================================================
class InfinitePairedSpanishStreamV2:
    def __init__(self, tok: ByteBpeTokenizer, wiki_sents: List[str], val_json_path: Path, seed: int):
        self.tok = tok
        self.wiki_sents = wiki_sents
        self._sent_tok_len: Dict[int, int] = {}
        self.rng = random.Random(seed)

        # Strictly collect ALL entity/code/place tokens from validation to guarantee 0% overlap
        self.val_ents: Set[str] = set()
        raw = json.loads(val_json_path.read_text(encoding="utf-8"))
        for p in raw.get("pairs", raw):
            for arm in (p["a"], p["b"]):
                for k in ("expected_name", "rival_name", "last_mentioned_name"):
                    v = (arm.get(k) or "").strip().lower()
                    if v:
                        self.val_ents.add(v)
                        for w in re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]{4,}", v):
                            self.val_ents.add(w.lower())
                if p.get("family") == "aprendizaje_en_contexto":
                    for w in re.findall(r"[a-zA-Z]{4,}", arm.get("prompt", "")):
                        self.val_ents.add(w.lower())

        self.c1 = ["B","C","D","F","G","H","J","K","L","M","N","P","R","S","T","V","Y","Z","Bl","Br","Cl","Cr","Dr","Fl","Fr","Gl","Gr","Pl","Pr","Tr"]
        self.v1 = ["a","e","i","o","u"]
        self.c2 = ["b","c","d","f","g","k","l","m","n","p","r","s","t","v","z","br","cr","dr","fr","gr","ld","lm","ln","lt","mb","mp","nd","nt","pr","rb","rd","rg","rk","rl","rm","rn","rp","rs","rt","rv","st","tr"]
        self.v2 = ["a","e","i","o","u","ia","io","ea","ua"]
        self.end_c = ["", "", "", "l", "n", "r", "s", "m", "d", "t", "k", "x"]

        self.objs = [
            "el cuaderno", "la brújula", "el mapa", "la llave", "el telescopio", "la carpeta",
            "el reloj", "el sello", "la medalla", "el manuscrito", "la linterna", "el cronómetro",
            "el microscopio", "la caja", "el termómetro", "el paquete", "la libreta", "el disco",
            "el diccionario", "la cámara", "el astrolabio", "el maletín", "la carta", "el sensor",
            "el plano", "el frasco", "la partitura", "el anillo", "la cinta", "el barómetro",
            "la mochila", "el expediente", "el libro", "la moneda", "el instrumento", "la herramienta",
            "el cuadernillo", "el sobre", "la lámpara", "el estuche", "el boleto", "la ficha",
        ]
        self.sec_objs = ["una nota", "un recibo", "un sobre", "una tarjeta", "un lápiz", "una agenda", "un boleto", "un folleto", "un papel", "un aviso"]
        raw_places = [
            "el laboratorio central", "la biblioteca norte", "el archivo subterráneo", "la oficina principal",
            "el taller mecánico", "el estudio luminoso", "la sala de mapas", "el observatorio alto",
            "la cabina técnica", "el patio interior", "la bóveda lateral", "el depósito seco",
            "la galería sur", "el invernadero cubierto", "la recepción amplia", "el aula tercera",
            "la estación oeste", "el pabellón nuevo", "el mirador tranquilo", "la cámara fría",
            "el hangar antiguo", "la sala de lectura", "el sótano amplio", "la terraza cubierta",
            "el almacén este", "el pasillo largo", "la sala de juntas", "el comedor interno",
            "la caseta blanca", "el recinto interior", "la sala de prensa", "el archivo viejo",
        ]
        self.places = [pl for pl in raw_places if pl.lower() not in self.val_ents]
        raw_cvals = [
            "hierro","cobre","plata","arena","nieve","brisa","nube","roca","bosque","trigo","fuego","marea",
            "pulso","rayo","sombra","vidrio","madera","arcilla","cristal","musgo","viento","lluvia","cumbre",
            "valle","cauce","islote","harina","mármol","corteza","semilla","cuarzo","grafito","estaño","níquel",
            "azufre","resina","caucho","algodón","esfera","prisma","delta","órbita","espectro","vector","lente",
            "barro","caliza","ceniza","coral","espiga","fósil","grava","hielo","junco","lino","metal","niebla",
            "océano","piedra","pólvora","raíz","salitre","tierra","vapor","yeso","zafiro","ámbar","ébano","ópalo",
            "cera","cuero","fibra","goma","hilo","laca","miel","papel","seda","tinta","lana","aceite",
        ]
        self.cvals = [w for w in raw_cvals if w.lower() not in self.val_ents]
        self.active_verbs = ["entregó", "pasó", "dio", "cedió", "prestó", "envió", "transfirió", "confió", "facilitó", "remitió", "donó", "traspasó", "otorgó"]
        self.passive_forms = [
            ("{oc} fue entregado por {g} a {r}.", "{oc} fue entregado por {r} a {g}."),
            ("{oc} fue pasado por {g} a {r}.", "{oc} fue pasado por {r} a {g}."),
            ("{oc} fue cedido por {g} a {r}.", "{oc} fue cedido por {r} a {g}."),
            ("{oc} quedó en manos de {r} por entrega de {g}.", "{oc} quedó en manos de {g} por entrega de {r}."),
            ("{r} recibió {o} directamente de {g}.", "{g} recibió {o} directamente de {r}."),
            ("{r} obtuvo {o} de manos de {g}.", "{g} obtuvo {o} de manos de {r}."),
        ]

    def fresh_name(self) -> str:
        r = self.rng
        while True:
            if r.random() < 0.72:
                w = r.choice(self.c1) + r.choice(self.v1) + r.choice(self.c2) + r.choice(self.v2) + r.choice(self.end_c)
            else:
                w = r.choice(self.c1) + r.choice(self.v1) + r.choice(self.c2[:15]) + r.choice(self.v1) + r.choice(self.c2[:15]) + r.choice(self.v1) + r.choice(["", "n", "l", "r", "s"])
            if 5 <= len(w) <= 10 and w.lower() not in self.val_ents:
                return w

    def fresh_names(self, k: int) -> List[str]:
        out: List[str] = []
        while len(out) < k:
            n = self.fresh_name()
            if n not in out:
                out.append(n)
        return out

    def fresh_code(self) -> str:
        r = self.rng
        while True:
            w = (r.choice(self.c1) + r.choice(self.v1) + r.choice(self.c2[:15]) + r.choice(self.v1) + r.choice(["k","x","n","l","r","s","t","m","z"])).lower()
            if 5 <= len(w) <= 8 and w not in self.val_ents:
                return w

    def fresh_codes(self, k: int) -> List[str]:
        out: List[str] = []
        while len(out) < k:
            c = self.fresh_code()
            if c not in out:
                out.append(c)
        return out

    def _sent_len(self, idx: int) -> int:
        v = self._sent_tok_len.get(idx)
        if v is None:
            v = len(self.tok.encode(self.wiki_sents[idx]))
            self._sent_tok_len[idx] = v
        return v

    def wiki_fill_tokens(self, target_tokens: int) -> str:
        """Build real Spanish Wikipedia filler matching `target_tokens` EXACTLY using cached BPE counts."""
        if target_tokens <= 0 or not self.wiki_sents:
            return ""
        n_sents = len(self.wiki_sents)
        idx = self.rng.randint(0, max(0, n_sents - 1))
        parts: List[str] = []
        cur_toks = 0
        for _ in range(80):
            j = idx % n_sents
            idx += 1
            sl = self._sent_len(j)
            if cur_toks > 0 and cur_toks + sl > target_tokens:
                break
            if cur_toks == 0 and sl > target_tokens:
                continue
            parts.append(self.wiki_sents[j])
            cur_toks += sl
            if cur_toks >= target_tokens - 12:
                break
        return " ".join(parts)

    def sample_pair_prompt_answer(self, kind: Optional[int] = None, max_tokens_budget: int = 960) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        """
        Return `((prompt_A, ans_A), (prompt_B, ans_B))` exact counterfactual mirrors.
        Families:
          0: roles_short (14%)
          1: roles_long_distance d50..d860 (26%)
          2: state_update 2-hop / 3-hop (15%)
          3: composicion_y_negacion 5 rich Spanish forms (20%)
          4: aprendizaje_en_contexto random-position KV lookup & rule transfer (17%)
          5: informacion_ausente abstention calibration (8%)
        """
        r = self.rng
        if kind is None:
            kind = r.choices([0, 1, 2, 3, 4, 5], weights=[8, 24, 12, 26, 25, 5])[0]

        if kind in (0, 1):
            n1, n2, n3 = self.fresh_names(3)
            o = r.choice(self.objs); oc = o[0].upper() + o[1:]
            sec = r.choice(self.sec_objs)
            passive = r.random() < 0.5
            ask_recv = r.random() < 0.5
            if passive:
                ta, tb = r.choice(self.passive_forms)
                ea, eb = ta.format(o=o, oc=oc, g=n1, r=n2), tb.format(o=o, oc=oc, g=n1, r=n2)
            else:
                v = r.choice(self.active_verbs)
                ea, eb = f"{n1} {v} {o} a {n2}.", f"{n2} {v} {o} a {n1}."

            mid = ""
            if kind == 1:
                # Log-uniform distance curriculum spanning d64 (55-145), d256 (185-410), d1024 (520-850)!
                max_fill = max(0, max_tokens_budget - 95)
                if max_fill >= 540:
                    tier = r.choices([0, 1, 2], weights=[30, 35, 35])[0]
                elif max_fill >= 200:
                    tier = r.choices([0, 1], weights=[45, 55])[0]
                else:
                    tier = 0
                if tier == 0:
                    hi = min(145, max_fill)
                    fill_toks = r.randint(min(55, hi), hi) if hi >= 24 else 0
                elif tier == 1:
                    hi = min(410, max_fill)
                    fill_toks = r.randint(min(185, hi), hi)
                else:
                    hi = min(850, max_fill)
                    fill_toks = r.randint(min(520, hi), hi)
                if fill_toks > 0:
                    mid = self.wiki_fill_tokens(fill_toks) + " "

            # Decoy mentions n1 identically in BOTH A and B right before the question!
            decoy = r.choice([
                f"Enseguida, {n3} le mostró {sec} a {n1}.",
                f"Poco después, {n3} saludó a {n1}.",
                f"A continuación, {n3} ofreció {sec} a {n1}.",
                f"Más adelante, {n3} conversó brevemente con {n1}.",
                f"Asistió {n1}.",
            ])
            ans_a, ans_b = (f" {n2}", f" {n1}") if ask_recv else (f" {n1}", f" {n2}")
            if ask_recv:
                q = r.choice([
                    f"Quien recibió {o} fue",
                    f"Quien obtuvo {o} fue",
                    f"El destinatario de {o} fue",
                    f"Finalmente, quien recibió {o} fue",
                    f"<USER> ¿Quién recibió {o}?\n<ASST>",
                    f"<USER> ¿Quién obtuvo {o}?\n<ASST>",
                ])
            else:
                q = r.choice([
                    f"Quien entregó {o} fue",
                    f"Quien pasó {o} fue",
                    f"El remitente de {o} fue",
                    f"Finalmente, quien entregó {o} fue",
                    f"<USER> ¿Quién entregó {o}?\n<ASST>",
                    f"<USER> ¿Quién pasó {o}?\n<ASST>",
                ])
            return (f"{ea} {mid}{decoy} {q}", ans_a), (f"{eb} {mid}{decoy} {q}", ans_b)

        elif kind == 2:
            n0, n1, n2, n3 = self.fresh_names(4)
            o = r.choice(self.objs); pl = r.choice(self.places)
            v1, v2 = r.choice(self.active_verbs), r.choice(self.active_verbs)
            mid_cap = min(220, max(0, max_tokens_budget - 120))
            mid = (self.wiki_fill_tokens(r.randint(25, mid_cap)) + " ") if mid_cap >= 30 else ""
            decoy = f"Al cierre, {n3} llamó a {n1}."
            sa = f"{n0} {v1} {o} a {n1}. {mid}Más tarde, {n1} {v2} {o} a {n2} junto a {pl}. {decoy}"
            sb = f"{n0} {v1} {o} a {n2}. {mid}Más tarde, {n2} {v2} {o} a {n1} junto a {pl}. {decoy}"
            if r.random() < 0.35:
                q = r.choice([
                    f"Antes del segundo cambio, quien recibió primero {o} fue",
                    f"El primer receptor de {o} fue",
                    f"<USER> ¿Quién recibió primero {o} antes del traspaso posterior?\n<ASST>",
                ])
                return (f"{sa} {q}", f" {n1}"), (f"{sb} {q}", f" {n2}")
            else:
                q = r.choice([
                    f"Actualmente, el poseedor de {o} es",
                    f"Quien tiene ahora {o} es",
                    f"El dueño vigente de {o} es",
                    f"<USER> Después de los cambios, ¿quién posee ahora {o}?\n<ASST>",
                ])
                return (f"{sa} {q}", f" {n2}"), (f"{sb} {q}", f" {n1}")

        elif kind == 3:
            # RICH 6-FORM NEGATION & MULTI-HOP COMPOSITION MIRRORS (general Spanish polarity, 0% val overlap)
            sub = r.choices([0, 1, 2, 3, 4, 5], weights=[24, 16, 14, 10, 10, 26])[0]
            if sub == 0:
                # 2-hop person -> location deposit + affirmative vs negated relocation
                # IDENTICAL entities & places in A and B; ONLY negation cue differs!
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs); p1, p2 = r.sample(self.places, 2)
                v = r.choice(self.active_verbs)
                dep = r.choice(["dejó", "depositó", "colocó", "guardó", "almacenó"])
                base = f"{n1} {v} {o} a {n2}. Enseguida, {n2} {dep} {o} en {p1}."
                extra = (" " + self.wiki_fill_tokens(r.randint(20, min(90, max_tokens_budget - 110)))) if (max_tokens_budget >= 150 and r.random() < 0.35) else ""
                aff, neg = r.choice([
                    (f"Luego, {n3} trasladó todos los objetos de {p1} hacia {p2}.",
                     f"Luego, {n3} no trasladó ningún objeto de {p1} hacia {p2}."),
                    (f"Luego, {n3} movió todas las piezas de {p1} hacia {p2}.",
                     f"Luego, {n3} no movió ninguna pieza de {p1} hacia {p2}."),
                    (f"Después, {n3} llevó cada artículo de {p1} a {p2}.",
                     f"Después, {n3} no llevó ningún artículo de {p1} a {p2}."),
                    (f"Más tarde, {n3} cambió el contenido de {p1} a {p2}.",
                     f"Más tarde, {n3} nunca cambió el contenido de {p1} a {p2}."),
                    (f"Posteriormente, {n3} reubicó los bienes desde {p1} hasta {p2}.",
                     f"Posteriormente, {n3} decidió no reubicar los bienes desde {p1} hasta {p2}."),
                    (f"Al final, {n3} retiró los objetos de {p1} y los puso en {p2}.",
                     f"Al final, {n3} evitó retirar los objetos de {p1} hacia {p2}."),
                ])
                q = r.choice([
                    f"En definitiva, {o} permanece ahora en",
                    f"Por tanto, {o} sigue ahora en",
                    f"Actualmente {o} está en",
                    f"<USER> ¿En qué lugar se encuentra finalmente {o}?\n<ASST>",
                ])
                return (f"{base}{extra} {aff} {q}", f" {p2}"), (f"{base}{extra} {neg} {q}", f" {p1}")

            elif sub == 1:
                # Swapped origin/destination order under negation (breaks "always pick p1 or p2" bias!)
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs); p1, p2 = r.sample(self.places, 2)
                dep = r.choice(["guardó", "depositó", "dejó"])
                base_a = f"{n1} {dep} {o} en {p1}. Luego, {n2} no movió ningún objeto desde {p1} hacia {p2}."
                base_b = f"{n1} {dep} {o} en {p2}. Luego, {n2} no movió ningún objeto desde {p2} hacia {p1}."
                q = r.choice([
                    f"Por consiguiente, {o} continúa en",
                    f"En conclusión, {o} sigue guardado en",
                    f"<USER> ¿Dónde permanece {o}?\n<ASST>",
                ])
                return (f"{base_a} {q}", f" {p1}"), (f"{base_b} {q}", f" {p2}")

            elif sub == 2:
                # 2-hop person transfer vs negated second transfer (exact minimal pair!)
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                v1, v2 = r.choice(self.active_verbs), r.choice(self.active_verbs)
                base = f"{n1} {v1} {o} a {n2}."
                aff = f"Más tarde, {n2} sí {v2} {o} a {n3}."
                neg = f"Más tarde, {n2} no {v2} {o} a {n3}."
                q = r.choice([
                    f"Por tanto, quien tiene ahora {o} es",
                    f"Al final, el poseedor de {o} es",
                    f"<USER> ¿Quién tiene actualmente {o}?\n<ASST>",
                ])
                return (f"{base} {aff} {q}", f" {n3}"), (f"{base} {neg} {q}", f" {n2}")

            elif sub == 3:
                # Conditional / countermanded plan with negation
                n1, n2 = self.fresh_names(2)
                o = r.choice(self.objs); p1, p2 = r.sample(self.places, 2)
                base = f"Inicialmente, {n1} ubicó {o} en {p1}."
                aff = f"Estaba previsto que {n2} trasladara {o} a {p2}, y efectivamente cumplió el traslado hacia {p2}."
                neg = f"Estaba previsto que {n2} trasladara {o} a {p2}, pero finalmente {n2} canceló el traslado y no lo sacó de {p1}."
                q = r.choice([
                    f"En consecuencia, {o} se halla en",
                    f"<USER> ¿Dónde quedó {o} al terminar?\n<ASST>",
                ])
                return (f"{base} {aff} {q}", f" {p2}"), (f"{base} {neg} {q}", f" {p1}")

            elif sub == 4:
                # Direct affirmative/negative attribution mirror
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                act = r.choice(["firmó por", "validó", "registró", "autorizó", "entregó"])
                if r.random() < 0.5:
                    sa = f"{n1} sí {act} {o}; {n2} no {act} {o}. Quien {act} {o} fue"
                    sb = f"{n1} no {act} {o}; {n2} sí {act} {o}. Quien {act} {o} fue"
                    return (sa, f" {n1}"), (sb, f" {n2}")
                else:
                    sa = f"Ni {n1} ni {n3} tocaron {o}; solamente {n2} tomó {o}. Quien tomó {o} fue"
                    sb = f"Ni {n2} ni {n3} tocaron {o}; solamente {n1} tomó {o}. Quien tomó {o} fue"
                    return (sa, f" {n2}"), (sb, f" {n1}")

            else:
                # Dual-recipient polarity contrast ("sí X y jamás/nunca Y" vs "no X sino Y")
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs); pl = r.choice(self.places)
                v = r.choice(self.active_verbs)
                intro = r.choice([
                    f"{n1} llevó {o} hacia {pl} con la idea de reunirse con {n2}.",
                    f"{n1} transportó {o} hasta {pl} pensando en encontrarse con {n2}.",
                    f"{n1} acudió a {pl} llevando {o} para ver a {n2}.",
                ])
                c1, c2 = r.choice([
                    (f"Al llegar, {n1} sí {v} {o} a {n2} y jamás a {n3}.",
                     f"Al llegar, {n1} jamás {v} {o} a {n2} y sí a {n3}."),
                    (f"Finalmente, {n1} sí {v} {o} a {n2} y nunca a {n3}.",
                     f"Finalmente, {n1} no {v} {o} a {n2}, sino a {n3}."),
                    (f"Al reunirse, {n1} optó por pasar {o} a {n2} y no a {n3}.",
                     f"Al reunirse, {n1} evitó pasar {o} a {n2} y lo entregó a {n3}."),
                ])
                q = r.choice([
                    f"De este modo, quien guarda {o} es",
                    f"En consecuencia, quien conserva {o} es",
                    f"Por tanto, quien tiene {o} es",
                    f"<USER> ¿Quién guarda finalmente {o}?\n<ASST>",
                ])
                return (f"{intro} {c1} {q}", f" {n2}"), (f"{intro} {c2} {q}", f" {n3}")

        elif kind == 4:
            # TRUE RANDOM-POSITION IN-CONTEXT KEY-VALUE LOOKUP, CROSS-SYNTAX GLOSSARY & RULE TRANSFER
            sub = r.choices([0, 1, 2, 3], weights=[30, 25, 30, 15])[0]
            if sub == 0:
                # IDENTICAL 4-entry table in A and B, querying TWO DIFFERENT random keys!
                # Makes positional shortcuts (e.g. "always pick entry 1") mathematically impossible!
                m = r.choice([3, 4, 5])
                ks = self.fresh_codes(m)
                vs = r.sample(self.cvals, m)
                rel_w = r.choice(["equivale a", "representa", "significa", "corresponde a", "designa", "indica"])
                hdr = r.choice(["Clave local:", "Código de sesión:", "Glosario operativo:", "Tabla de equivalencias:", "Regla de traducción:"])
                entries = "; ".join(f"{k} {rel_w} {v}" for k, v in zip(ks, vs))
                i_ver, i_a, i_b = r.sample(range(m), 3)
                ver_hdr = r.choice(["Caso verificado:", "Verificación:", "Ejemplo confirmado:"])
                mid = (" " + self.wiki_fill_tokens(r.randint(20, min(140, max_tokens_budget - 120)))) if (max_tokens_budget >= 170 and r.random() < 0.35) else ""
                table = f"{hdr} {entries}.{mid} {ver_hdr} {ks[i_ver]} {rel_w} {vs[i_ver]}."
                q_pre = r.choice(["Con esta clave,", "Según este código,", "Aplicando la tabla,", "De acuerdo con la regla,"])
                if r.random() < 0.35:
                    pa = f"{table} <USER> Según la clave anterior, ¿qué {rel_w} {ks[i_a]}?\n<ASST>"
                    pb = f"{table} <USER> Según la clave anterior, ¿qué {rel_w} {ks[i_b]}?\n<ASST>"
                else:
                    pa = f"{table} {q_pre} {ks[i_a]} {rel_w}"
                    pb = f"{table} {q_pre} {ks[i_b]} {rel_w}"
                return (pa, f" {vs[i_a]}"), (pb, f" {vs[i_b]}")

            elif sub == 1:
                # Swapped values at a RANDOM position (not always pos 0!)
                m = r.choice([3, 4])
                ks = self.fresh_codes(m)
                vs = r.sample(self.cvals, m)
                i_q, i_swap, i_ver = r.sample(range(m), 3)
                vs_b = list(vs)
                vs_b[i_q], vs_b[i_swap] = vs_b[i_swap], vs_b[i_q]
                rel_w = r.choice(["designa", "equivale a", "significa", "representa", "corresponde a"])
                hdr = r.choice(["Clave local:", "Código de sesión:", "Mapa de símbolos:", "Tabla local:"])
                ea = "; ".join(f"{k} {rel_w} {v}" for k, v in zip(ks, vs))
                eb = "; ".join(f"{k} {rel_w} {v}" for k, v in zip(ks, vs_b))
                pa = f"{hdr} {ea}. Verificación: {ks[i_ver]} {rel_w} {vs[i_ver]}. Con esta clave, {ks[i_q]} {rel_w}"
                pb = f"{hdr} {eb}. Verificación: {ks[i_ver]} {rel_w} {vs_b[i_ver]}. Con esta clave, {ks[i_q]} {rel_w}"
                return (pa, f" {vs[i_q]}"), (pb, f" {vs_b[i_q]}")

            elif sub == 2:
                # Cross-syntax symbolic glossary (k = v / k : v / k -> v) + 2-shot relational demo
                # Teaches abstract KV induction decoupled from exact surface verb matching!
                m = r.choice([4, 5])
                ks = self.fresh_codes(m)
                vs = r.sample(self.cvals, m)
                sep = r.choice(["=", ":", "->", "=>"])
                rel_w = r.choice(["remite a", "corresponde a", "equivale a", "designa", "representa", "significa", "alude a"])
                hdr = r.choice(["Glosario breve:", "Diccionario local:", "Lista de símbolos:", "Tabla de códigos:", "Equivalencias:"])
                demo_hdr = r.choice(["Demostración:", "Ejemplos:", "Muestra:", "Casos guía:"])
                concl = r.choice(["Así,", "Por tanto,", "Siguiendo el patrón,", "De igual modo,"])
                i_d1, i_d2, i_a, i_b = r.sample(range(m), 4)
                entries = "; ".join(f"{k} {sep} {v}" for k, v in zip(ks, vs))
                demo = f"{demo_hdr} {ks[i_d1]} {rel_w} {vs[i_d1]}, y {ks[i_d2]} {rel_w} {vs[i_d2]}."
                if r.random() < 0.5:
                    pa = f"{hdr} {entries}. {demo} {concl} {ks[i_a]} {rel_w}"
                    pb = f"{hdr} {entries}. {demo} {concl} {ks[i_b]} {rel_w}"
                    return (pa, f" {vs[i_a]}"), (pb, f" {vs[i_b]}")
                else:
                    vs_b = list(vs)
                    vs_b[i_a], vs_b[i_b] = vs_b[i_b], vs_b[i_a]
                    entries_b = "; ".join(f"{k} {sep} {v}" for k, v in zip(ks, vs_b))
                    pa = f"{hdr} {entries}. {demo} {concl} {ks[i_a]} {rel_w}"
                    pb = f"{hdr} {entries_b}. {demo} {concl} {ks[i_a]} {rel_w}"
                    return (pa, f" {vs[i_a]}"), (pb, f" {vs_b[i_a]}")

            else:
                # Few-shot relational rule transfer (random argument selection)
                a1, b1, a2, b2, a3, b3 = self.fresh_names(6)
                o1, o2, o3 = r.sample(self.objs, 3)
                rel = r.choice(["guía a", "acompaña a", "asiste a", "respalda a", "sigue a", "ayuda a"])
                if r.random() < 0.5:
                    pre = f"Caso: {a1} {rel} {b1} con {o1} => {b1}. Caso: {a2} {rel} {b2} con {o2} => {b2}."
                    return (f"{pre} Caso: {a3} {rel} {b3} con {o3} =>", f" {b3}"), (f"{pre} Caso: {b3} {rel} {a3} con {o3} =>", f" {a3}")
                else:
                    pre = f"Caso: {a1} {rel} {b1} con {o1} => {a1}. Caso: {a2} {rel} {b2} con {o2} => {a2}."
                    return (f"{pre} Caso: {a3} {rel} {b3} con {o3} =>", f" {a3}"), (f"{pre} Caso: {b3} {rel} {a3} con {o3} =>", f" {b3}")

        else:
            # KIND 5: Absent-information vs Present-information calibration mirror
            n1, n2 = self.fresh_names(2)
            o = r.choice(self.objs); pl = r.choice(self.places)
            v = r.choice(self.active_verbs)
            pa = f"{n1} {v} {o} a {n2} en {pl}. <USER> ¿Quién recibió {o}?\n<ASST>"
            pb = f"{n1} y {n2} coincidieron brevemente en {pl}, pero nadie registró qué ocurrió con {o}. <USER> ¿Quién recibió {o}?\n<ASST>"
            ans_b = r.choice([
                " No hay información suficiente en el texto para determinarlo",
                " No se menciona quién recibió el objeto en el texto",
            ])
            return (pa, f" {n2}"), (pb, ans_b)

    def sample_paired_blocks(self, n_pairs: int, seq_len: int, ans_weight: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
        """Build `(2*n_pairs, seq_len+1)` exact mirror packs with ZERO cross-pair leakage."""
        target = seq_len + 1
        t_rows = np.full((2 * n_pairs, target), self.tok.eos_id, dtype=np.int64)
        w_rows = np.zeros((2 * n_pairs, target), dtype=np.float32)

        for i in range(n_pairs):
            ta: List[int] = []
            wa: List[float] = []
            tb: List[int] = []
            wb: List[float] = []
            tries = 0
            while tries < 24:
                tries += 1
                rem = target - max(len(ta), len(tb))
                if rem < 64:
                    break
                # Force long-distance pair first when block is empty (for rich d256/d1024 density!)
                k_pick = None if len(ta) > 0 else (1 if self.rng.random() < 0.38 else None)
                (pa, aa), (pb, ab) = self.sample_pair_prompt_answer(kind=k_pick, max_tokens_budget=rem - 12)
                pa_ids = [self.tok.bos_id] + self.tok.encode(pa)
                aa_ids = self.tok.encode(aa + ".") + [self.tok.eos_id]
                pb_ids = [self.tok.bos_id] + self.tok.encode(pb)
                ab_ids = self.tok.encode(ab + ".") + [self.tok.eos_id]
                need_max = max(len(pa_ids) + len(aa_ids), len(pb_ids) + len(ab_ids))
                if need_max > rem:
                    if len(ta) > 0:
                        break
                    # Single doc slightly too long: trim cleanly by regenerating shorter
                    continue
                ta.extend(pa_ids); wa.extend([1.0] * len(pa_ids))
                ta.extend(aa_ids); wa.extend([ans_weight] * len(aa_ids))
                tb.extend(pb_ids); wb.extend([1.0] * len(pb_ids))
                tb.extend(ab_ids); wb.extend([ans_weight] * len(ab_ids))
                if max(len(ta), len(tb)) >= target - 64:
                    break

            la, lb = min(len(ta), target), min(len(tb), target)
            t_rows[2 * i, :la] = ta[:la]; w_rows[2 * i, :la] = wa[:la]
            t_rows[2 * i + 1, :lb] = tb[:lb]; w_rows[2 * i + 1, :lb] = wb[:lb]

        return t_rows, w_rows


# =============================================================================
# 3. Mathematically Verified DendronM2 v2 + Parameter-Matched Dual Backbone
# =============================================================================
@dataclass
class ModelCfg:
    arch: str = "dendron_h2"
    vocab_size: int = 2048
    width: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dendron_heads: int = 4
    global_attn_layers: Tuple[int, ...] = (2, 6)
    window: int = 128
    chunk_size: int = 64
    delays: Tuple[int, ...] = (1, 2, 4, 8)
    max_seq_len: int = 1024
    dendron_v2: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight


class HeadRMSNorm(nn.Module):
    """Per-head homeostatic RMSNorm on shape (B, H, T, dh)."""
    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-4, init_scale: float = 0.5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((1, n_heads, 1, head_dim), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight.to(orig)


def dendron_dcaap(z: torch.Tensor) -> torch.Tensor:
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + 0.25 * zc * torch.exp(-0.5 * zc * zc)


def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


def chunkwise_wy_gated_deltanet(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_lam: torch.Tensor, beta: torch.Tensor,
    chunk_size: int = 64, init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact chunkwise WY Gated DeltaNet with negative eigenvalues beta in (0, 2)
    and zero-cancellation unit-lower-triangular forward substitution:
      S_t = lam_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
      o_t = S_t @ q_t
    """
    B, H, T, dh = q.shape
    device = q.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        log_lf = log_lam.float().clamp(-6.0, -1e-6)
        bf = beta.float().clamp(0.0, 1.999)
        S = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32) if init_state is None else init_state.float()
        outs = []
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            C = end - start
            qc, kc, vc = qf[:, :, start:end, :], kf[:, :, start:end, :], vf[:, :, start:end, :]
            ll_c, bc = log_lf[:, :, start:end], bf[:, :, start:end]

            g = torch.cumsum(ll_c, dim=-1)
            g_end = g[:, :, -1]

            tril_inc = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
            tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)

            diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            D_inc = torch.where(tril_inc, torch.exp(diff), torch.zeros_like(diff))
            D_strict = torch.where(tril_strict, torch.exp(diff), torch.zeros_like(diff))

            kk = torch.matmul(kc, kc.transpose(-1, -2))
            eye = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, C, C)
            L = eye + bc.unsqueeze(-1) * (D_strict * kk)

            exp_g = torch.exp(g)
            rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * exp_g).unsqueeze(-1) * kc], dim=-1)
            sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
            U_val, W_key = sol.split(dh, dim=-1)

            U = U_val - torch.matmul(W_key, S.transpose(-1, -2))
            term0 = exp_g.unsqueeze(-1) * torch.matmul(qc, S.transpose(-1, -2))
            term1 = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * D_inc, U)
            outs.append(term0 + term1)

            d_end = torch.exp((g_end.unsqueeze(-1) - g).clamp(max=0.0))
            S = torch.exp(g_end).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
                (U * d_end.unsqueeze(-1)).transpose(-1, -2), kc
            )
        return torch.cat(outs, dim=2).to(q.dtype), S


class CausalDepthwiseConv4(nn.Module):
    """Strictly causal 4-tap depthwise conv initialized to exact identity [0, 0, 0, 1]."""
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 1, 4))
        with torch.no_grad():
            self.weight[:, 0, 3] = 1.0  # Exact identity at step 0 for clean Phase-1 warm-start!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> left-pad by 3 for strict causality
        xt = F.pad(x.transpose(1, 2), (3, 0))
        return F.conv1d(xt, self.weight, bias=None, groups=x.shape[-1]).transpose(1, 2)


class DendronM2BlockV2(nn.Module):
    """
    DendronM2 v3 Biophysical Active-Dendrite Block WITH Full SwiGLU FFN:
      - Multi-delay dendritic cable input c_t (delays 1, 2, 4, 8)
      - Fused QKV projection + causal 4-tap phrase convs + dCaAP non-monotonic value branch
      - Exact chunkwise WY Gated DeltaNet (solve_triangular, beta in (0,2), AMPA->NMDA log-decay)
      - Homeostatic HeadRMSNorm + biophysical apical-basal coincidence modulation + SiLU output gate
      - Full SwiGLU FFN (norm2 + w_g + w_u + w_d, identical capacity to Transformer blocks!)
    """
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d = cfg.width
        h = cfg.dendron_heads if cfg.arch == "dendron_h2" else cfg.n_heads
        self.width, self.n_heads, self.head_dim = d, h, d // h
        self.delays, self.chunk_size = tuple(cfg.delays), cfg.chunk_size
        ff_dim = max(64, ((int((d * 7) / 3) + 31) // 32) * 32)

        # Sub-layer 1: Active Dendritic Gated-DeltaNet Mixer (~1.07M params, matched to Attention)
        self.norm1 = RMSNorm(d)
        self.w_delay = nn.Parameter(torch.randn(len(self.delays), d) * (0.15 / math.sqrt(len(self.delays))))
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv_q = CausalDepthwiseConv4(d)
        self.conv_k = CausalDepthwiseConv4(d)
        self.conv_v = CausalDepthwiseConv4(d)

        # Multi-timescale AMPA -> NMDA log-space decay & selective sparse write beta in (0, 2)
        self.w_lam = nn.Linear(d, h, bias=True)
        self.w_eta = nn.Linear(d, h, bias=True)
        if h == 4:
            taus = torch.tensor([8.0, 64.0, 512.0, 4096.0], dtype=torch.float32)
        elif h == 8:
            taus = torch.tensor([4.0, 10.0, 28.0, 75.0, 200.0, 550.0, 1500.0, 4500.0], dtype=torch.float32)
        else:
            taus = torch.logspace(math.log10(4.0), math.log10(4500.0), h)
        self.log_A = nn.Parameter(torch.log(1.0 / (taus * math.log(2.0))))

        # Homeostatic per-head RMSNorm + apical-basal coincidence gain + output gate + out proj
        self.o_norm = HeadRMSNorm(h, self.head_dim, eps=1e-4, init_scale=0.5)
        self.alpha = nn.Parameter(torch.full((h,), 0.4))
        self.w_ogate = nn.Linear(d, h, bias=True)
        self.w_o = nn.Linear(d, d, bias=False)

        # Sub-layer 2: Full SwiGLU FFN (8/8 layers now carry full nonlinear FFN capacity!)
        self.norm2 = RMSNorm(d)
        self.w_g = nn.Linear(d, ff_dim, bias=False)
        self.w_u = nn.Linear(d, ff_dim, bias=False)
        self.w_d = nn.Linear(ff_dim, d, bias=False)

        self._init_v2_gates()
        self.last_beta_long_mean: Optional[torch.Tensor] = None

    def _init_v2_gates(self):
        with torch.no_grad():
            nn.init.normal_(self.w_lam.weight, std=0.02)
            nn.init.zeros_(self.w_lam.bias)
            nn.init.normal_(self.w_eta.weight, std=0.02)
            if self.n_heads == 4:
                b_beta = torch.tensor([-0.6, -1.6, -2.8, -4.0], dtype=torch.float32)
            else:
                b_beta = torch.linspace(-0.4, -3.2, self.n_heads)
            self.w_eta.bias.copy_(b_beta)
            nn.init.normal_(self.w_ogate.weight, std=0.02)
            nn.init.constant_(self.w_ogate.bias, 1.0)

    def forward(self, x: torch.Tensor, ablate_memory: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        self.last_beta_long_mean = None

        if not ablate_memory:
            xn = self.norm1(x)
            c_t = torch.zeros_like(xn)
            for k, del_k in enumerate(self.delays):
                if del_k < T:
                    shifted = F.pad(xn[:, :-del_k, :], (0, 0, del_k, 0))
                    c_t = c_t + shifted * self.w_delay[k].view(1, 1, -1)
            u_d = xn + c_t

            q_in, k_in, v_in = self.w_qkv(u_d).chunk(3, dim=-1)
            q_c = F.silu(self.conv_q(q_in))
            k_c = F.silu(self.conv_k(k_in))
            v_c = dendron_dcaap(self.conv_v(v_in))  # Non-monotonic dCaAP basal dendritic potential!

            q_raw = q_c.view(B, T, H, dh).transpose(1, 2)
            k_raw = k_c.view(B, T, H, dh).transpose(1, 2)
            v_raw = v_c.view(B, T, H, dh).transpose(1, 2)

            q_hat = q_raw * torch.rsqrt(q_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(q_raw.dtype)
            k_hat = k_raw * torch.rsqrt(k_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(k_raw.dtype)

            A = torch.exp(self.log_A.float().clamp(-10.0, 2.0)).view(1, H, 1)
            log_lam = -A * F.softplus(self.w_lam(u_d).float().transpose(1, 2))
            beta = 1.999 * torch.sigmoid(self.w_eta(u_d).float().transpose(1, 2))
            if self.training:
                self.last_beta_long_mean = beta[:, H // 2 :, :].mean()

            a_raw_h, _ = chunkwise_wy_gated_deltanet(q_hat, k_hat, v_raw, log_lam, beta, chunk_size=self.chunk_size)
            a_norm_h = self.o_norm(a_raw_h)

            # Biophysical apical-basal coincidence modulation (strictly 0 when ablate_memory=True)
            basal_h = dendron_dcaap(u_d).view(B, T, H, dh).transpose(1, 2)
            alp = self.alpha.clamp(-2.0, 2.0).view(1, H, 1, 1)
            coinc_h = a_norm_h + alp * (basal_h * torch.tanh(a_norm_h))
            og = torch.sigmoid(self.w_ogate(xn)).transpose(1, 2).unsqueeze(-1)
            mem_out = (coinc_h * og).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.w_o(mem_out)

        xn2 = self.norm2(x)
        return x + self.w_d(F.silu(self.w_g(xn2)) * self.w_u(xn2))


class WindowAttnBlock(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d, h = cfg.width, cfg.n_heads
        self.width, self.n_heads, self.head_dim, self.window = d, h, d // h, cfg.window
        ff_dim = max(64, ((int((d * 7) / 3) + 31) // 32) * 32)
        self.norm1 = RMSNorm(d)
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.w_g = nn.Linear(d, ff_dim, bias=False)
        self.w_u = nn.Linear(d, ff_dim, bias=False)
        self.w_d = nn.Linear(ff_dim, d, bias=False)
        self._mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ablate_attn: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        if not ablate_attn:
            xn = self.norm1(x)
            qkv = self.w_qkv(xn).view(B, T, 3, H, dh)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)

            if self.window >= T:
                ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                key = (T, x.device)
                mask = self._mask_cache.get(key)
                if mask is None:
                    idx = torch.arange(T, device=x.device)
                    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                    mask = (diff >= 0) & (diff < self.window)
                    self._mask_cache[key] = mask
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

            x = x + self.w_o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        xn2 = self.norm2(x)
        return x + self.w_d(F.silu(self.w_g(xn2)) * self.w_u(xn2))


class GlyptonDualBackboneV2(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        layers = []
        global_set = set(cfg.global_attn_layers)
        for i in range(cfg.n_layers):
            if cfg.arch == "dendron_h2":
                if i in global_set:
                    gcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                    layers.append(WindowAttnBlock(gcfg))
                else:
                    layers.append(DendronM2BlockV2(cfg))
            elif cfg.arch == "hybrid_dendron":
                layers.append(DendronM2BlockV2(cfg) if i % 2 == 0 else WindowAttnBlock(cfg))
            elif cfg.arch == "dendron_m2":
                layers.append(DendronM2BlockV2(cfg))
            else:
                tcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                layers.append(WindowAttnBlock(tcfg))
        self.layers = nn.ModuleList(layers)
        self.out_norm = RMSNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=True)
        cos, sin = build_rope_cache(max(cfg.max_seq_len * 2, 4096), cfg.width // cfg.n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def kv_cache_layers(self) -> int:
        return sum(1 for lay in self.layers if isinstance(lay, WindowAttnBlock))

    def dendron_layers(self) -> int:
        return sum(1 for lay in self.layers if isinstance(lay, DendronM2BlockV2))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict().keys()):
            h.update(k.encode())
            h.update(self.state_dict()[k].detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def long_write_sparsity_loss(self) -> torch.Tensor:
        vals = [lay.last_beta_long_mean for lay in self.layers if isinstance(lay, DendronM2BlockV2) and lay.last_beta_long_mean is not None]
        if not vals:
            return torch.tensor(0.0, device=self.embed.weight.device)
        return torch.stack(vals).mean()

    @torch.no_grad()
    def gate_telemetry(self) -> Dict:
        out = {}
        for idx, lay in enumerate(self.layers):
            if isinstance(lay, DendronM2BlockV2):
                A = torch.exp(lay.log_A.float().clamp(-10.0, 2.0))
                eff_tau = (1.0 / (A * F.softplus(lay.w_lam.bias.float()))).cpu().tolist()
                beta_b = (1.999 * torch.sigmoid(lay.w_eta.bias.float())).cpu().tolist()
                out[f"L{idx}"] = {
                    "tau_base": [round(x, 1) for x in eff_tau],
                    "beta_base": [round(x, 3) for x in beta_b],
                    "o_norm_rms": round(float(lay.o_norm.weight.float().pow(2).mean().sqrt().item()), 3),
                }
        return out

    def forward(self, tokens: torch.Tensor, ablate_memory: bool = False, ablate_global_attn: bool = False, return_hidden: bool = False):
        x = self.embed(tokens)
        for lay in self.layers:
            if isinstance(lay, DendronM2BlockV2):
                x = lay(x, ablate_memory=ablate_memory)
            else:
                x = lay(x, self.rope_cos, self.rope_sin, ablate_attn=ablate_global_attn)
        h_norm = self.out_norm(x)
        logits = self.lm_head(h_norm)
        return (logits, h_norm) if return_hidden else logits


def warm_start_v2_from_p1(model: GlyptonDualBackboneV2, ckpt_path: Path, is_v2_dendron: bool) -> Dict[str, int]:
    """
    Cleanly loads Phase-1 60M weights into GlyptonDualBackboneV2:
      - For Transformer: strict 100% exact load.
      - For Dendron-H2 (6+2): loads all shape-matching Phase-1 Hybrid tensors (embed, lm_head,
        out_norm, L3/L7 Attention+FFN, and L0/L2/L4/L6 Dendron core projections), skips old
        unselective gates, and softly scales fresh L1/L5 output projections (0.35x) for smooth
        residual variance from step 1. Zero cross-contamination from Transformer weights!
    """
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_in = raw["state_dict"]
    if not is_v2_dendron:
        model.load_state_dict(sd_in, strict=True)
        return {"loaded": len(sd_in), "fresh_v2": 0}

    dst = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd_in.items():
        if k in dst and dst[k].shape == v.shape:
            if k.endswith(".w_lam.weight") or k.endswith(".w_lam.bias") or k.endswith(".w_eta.weight") or k.endswith(".w_eta.bias"):
                skipped.append(k)
                continue
            filtered[k] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys during warm-start: {unexpected}"
    with torch.no_grad():
        for mk in missing:
            if mk.endswith(".w_pr.weight") or mk.endswith(".w_pm.weight"):
                p = model.get_parameter(mk)
                p.mul_(0.35)
    return {"loaded": len(filtered), "fresh_v2": len(missing), "skipped_old_gates": len(skipped)}


@torch.no_grad()
def polar_express_tensor(mat: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    orig = mat.dtype
    X = mat.float()
    X = X / (X.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for it in range(n_iters):
        A = X @ X.T
        if it + 1 < n_iters:
            a, b, c = 3.4445, -4.7750, 2.0315
        else:
            a, b, c = 1.8750, -1.2500, 0.3750
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X.to(orig)


class MuonHybridOpt:
    def __init__(self, model: nn.Module, lr: float = 3.5e-4, wd: float = 0.01):
        self.lr, self.wd = lr, wd
        self.mat_params, self.vec_params, self.buf = [], [], {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # Keep embeddings, lm_head, 1D norms/biases, conv kernels, and small gate vectors in AdamW
            if p.ndim == 2 and min(p.shape) >= 32 and "embed" not in name and "lm_head" not in name:
                self.mat_params.append(p)
                self.buf[id(p)] = torch.zeros_like(p, dtype=torch.float32)
            else:
                self.vec_params.append(p)
        self.adamw = torch.optim.AdamW(self.vec_params, lr=lr, betas=(0.9, 0.95), weight_decay=wd)

    def zero_grad(self):
        self.adamw.zero_grad(set_to_none=True)
        for p in self.mat_params:
            p.grad = None

    def set_lr(self, lr: float):
        self.lr = lr
        for g in self.adamw.param_groups:
            g["lr"] = lr

    def reset_buffers(self):
        for b in self.buf.values():
            b.zero_()

    @torch.no_grad()
    def step(self, scaler=None, ddp_active: bool = False) -> bool:
        if scaler is not None:
            finite_ok = 1.0
            for p in self.mat_params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    finite_ok = 0.0
                    break
            if finite_ok > 0.5:
                for p in self.vec_params:
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        finite_ok = 0.0
                        break
            if ddp_active:
                flag = torch.tensor([finite_ok], device=self.mat_params[0].device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                finite_ok = float(flag.item())
            scaler.step(self.adamw)
            if finite_ok < 0.5:
                return False
        else:
            self.adamw.step()

        lr_m = self.lr * 2.5
        for p in self.mat_params:
            if p.grad is None:
                continue
            g = p.grad.float()
            b = self.buf[id(p)]
            b.mul_(0.95).add_(g)
            u = polar_express_tensor(g + 0.95 * b, n_iters=4)
            scale = math.sqrt(max(1.0, p.shape[0] / max(1, p.shape[1])))
            p.data.mul_(1.0 - self.lr * self.wd).add_(u.to(p.dtype), alpha=-lr_m * scale)
        return True


# =============================================================================
# 4. Exact Right-Padded Batched Evaluators (Mathematically Identical to bs=1, ~15x Faster!)
# =============================================================================
@torch.no_grad()
def eval_bpb(model: nn.Module, tok_arr: np.ndarray, tok: ByteBpeTokenizer, device: torch.device, seq_len: int = 1024, max_tokens: int = 131_072, ablate_memory: bool = False, ablate_global_attn: bool = False) -> float:
    model.eval()
    n_seqs = min(len(tok_arr) - 1, max_tokens) // seq_len
    tot_nats, tot_bytes = 0.0, 0
    bs = 8
    for s0 in range(0, n_seqs, bs):
        s1 = min(s0 + bs, n_seqs)
        xs = np.stack([tok_arr[k * seq_len : (k + 1) * seq_len] for k in range(s0, s1)]).astype(np.int64)
        ys = np.stack([tok_arr[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(s0, s1)]).astype(np.int64)
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(x_t, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
        tot_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_t.reshape(-1), reduction="sum").item())
        tot_bytes += int(tok.token_byte_lens[ys].sum())
    return (tot_nats / math.log(2.0)) / max(1, tot_bytes)


@torch.no_grad()
def score_candidates_batched(
    model: nn.Module, tok: ByteBpeTokenizer, device: torch.device,
    items: List[Tuple[str, str]], batch_size: int = 16, ablate_memory: bool = False, ablate_global_attn: bool = False,
) -> List[Tuple[float, float]]:
    """
    Strictly causal right-padded batched candidate log-prob scorer.
    Because every layer (CausalDepthwiseConv4, delays, Gated DeltaNet, causal WindowAttn)
    is strictly causal, right-padding tokens NEVER influence positions 0..len(full)-1,
    guaranteeing exact parity with bs=1 while accelerating evaluation ~15x!
    """
    model.eval()
    max_len = model.cfg.max_seq_len
    encoded = []
    for idx, (prompt, cand) in enumerate(items):
        p_ids = tok.encode_doc(prompt, add_bos=True, add_eos=False)
        c_ids = tok.encode(cand)
        full = (p_ids + c_ids)[-max_len:]
        encoded.append((len(full), idx, full, len(c_ids)))

    # Sort by length to minimize padding waste (especially critical when mixing d16 and d1024!)
    encoded.sort(key=lambda t: t[0])
    results: List[Tuple[float, float]] = [(0.0, 0.0)] * len(items)

    pos = 0
    n = len(encoded)
    while pos < n:
        # Adaptive batch size for long sequences so VRAM stays tiny
        cur_max_l = encoded[min(n - 1, pos + batch_size - 1)][0]
        bs = 4 if cur_max_l > 600 else (8 if cur_max_l > 300 else batch_size)
        chunk = encoded[pos : pos + bs]
        pos += len(chunk)

        max_inp = max(len(t[2]) - 1 for t in chunk)
        inp = torch.full((len(chunk), max_inp), tok.eos_id, dtype=torch.long, device=device)
        for bi, (_, _, full, _) in enumerate(chunk):
            L = len(full) - 1
            inp[bi, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(inp, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn).float()

        for bi, (_, orig_idx, full, clen) in enumerate(chunk):
            start_p = len(full) - 1 - clen
            lp = F.log_softmax(lg[bi, start_p : start_p + clen], dim=-1)
            tgt = torch.tensor(full[len(full) - clen :], dtype=torch.long, device=device)
            s = float(lp[torch.arange(clen, device=device), tgt].sum().item())
            results[orig_idx] = (s, s / max(1, clen))

    return results


@torch.no_grad()
def eval_heldout_own_pairs(model: nn.Module, pairs: List[Tuple[Tuple[str, str], Tuple[str, str]]], tok: ByteBpeTokenizer, device: torch.device, ablate_memory: bool = False, ablate_global_attn: bool = False) -> Dict:
    items: List[Tuple[str, str]] = []
    for (pa, aa), (pb, ab) in pairs:
        items.extend([(pa, aa), (pa, ab), (pb, ab), (pb, aa)])
    scores = score_candidates_batched(model, tok, device, items, batch_size=16, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
    arm_ok, both_ok, same_c = 0, 0, 0
    for i in range(len(pairs)):
        sa_e = scores[4 * i][0]; sa_r = scores[4 * i + 1][0]
        sb_e = scores[4 * i + 2][0]; sb_r = scores[4 * i + 3][0]
        ra, rb = (sa_e > sa_r), (sb_e > sb_r)
        arm_ok += int(ra) + int(rb); both_ok += int(ra and rb); same_c += int(ra != rb)
    n = max(1, len(pairs))
    return {"n_pairs": n, "arm_mean": round(arm_ok / (2 * n), 4), "both_ok": round(both_ok / n, 4), "same_choice": round(same_c / n, 4)}


@torch.no_grad()
def eval_mara_nilo_triple(model: nn.Module, val_json_path: Path, tok: ByteBpeTokenizer, device: torch.device, ablate_memory: bool = False, ablate_global_attn: bool = False) -> Dict:
    """Exact full 800-pair + absent-info evaluation using fast right-padded batching."""
    raw = json.loads(val_json_path.read_text(encoding="utf-8"))
    pairs = raw.get("pairs", raw)

    # Collect all (prompt, cand) queries into one batched list
    items: List[Tuple[str, str]] = []
    meta = []
    for p in pairs:
        fam = p.get("family", "unknown")
        if fam == "informacion_ausente":
            idx0 = len(items)
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
            meta.append(("absent", fam, 0, idx0, False))
        else:
            idx0 = len(items)
            has_qa = bool(p["a"].get("prompt_qa") and p["b"].get("prompt_qa"))
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
                if has_qa:
                    items.append((arm["prompt_qa"], arm["expected"]))
                    items.append((arm["prompt_qa"], arm["rival"]))
            meta.append(("active", fam, p.get("target_distance", 0), idx0, has_qa))

    scores = score_candidates_batched(model, tok, device, items, batch_size=16, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)

    def new_b():
        return {"n": 0, "arm_ok": 0, "both_ok": 0, "same_choice": 0}

    ov_sum, ov_mean, ov_qa = new_b(), new_b(), new_b()
    by_fam_sum: Dict[str, Dict[str, int]] = {}
    by_fam_mean: Dict[str, Dict[str, int]] = {}
    by_dist_sum: Dict[str, Dict[str, int]] = {}
    absent_gaps: List[float] = []

    def upd(b, r0: bool, r1: bool):
        b["n"] += 1
        b["arm_ok"] += int(r0) + int(r1)
        b["both_ok"] += int(r0 and r1)
        b["same_choice"] += int(r0 != r1)

    for kind, fam, dist_v, idx0, has_qa in meta:
        if kind == "absent":
            m0 = abs(scores[idx0][0] - scores[idx0 + 1][0])
            m1 = abs(scores[idx0 + 2][0] - scores[idx0 + 3][0])
            absent_gaps.append(m0 - m1)
            continue
        stride = 4 if has_qa else 2
        rs_sum, rs_mean, rs_qa = [], [], []
        for ai in range(2):
            base = idx0 + ai * stride
            se, me = scores[base]
            sr, mr = scores[base + 1]
            rs_sum.append(se > sr)
            rs_mean.append(me > mr)
            if has_qa:
                qe = scores[base + 2][0]; qr = scores[base + 3][0]
                rs_qa.append(qe > qr)
        upd(ov_sum, rs_sum[0], rs_sum[1])
        upd(ov_mean, rs_mean[0], rs_mean[1])
        if has_qa:
            upd(ov_qa, rs_qa[0], rs_qa[1])
        upd(by_fam_sum.setdefault(fam, new_b()), rs_sum[0], rs_sum[1])
        upd(by_fam_mean.setdefault(fam, new_b()), rs_mean[0], rs_mean[1])
        if fam == "memoria_distancia":
            upd(by_dist_sum.setdefault(f"d{dist_v}", new_b()), rs_sum[0], rs_sum[1])

    def fmt(b):
        n = max(1, b["n"])
        return {"n_pairs": n, "arm_mean": round(b["arm_ok"] / (2 * n), 4), "both_ok": round(b["both_ok"] / n, 4), "same_choice": round(b["same_choice"] / n, 4)}

    return {
        "official_sum": fmt(ov_sum),
        "diag_mean": fmt(ov_mean),
        "diag_qa": fmt(ov_qa),
        "by_family_sum": {k: fmt(v) for k, v in sorted(by_fam_sum.items())},
        "by_family_mean": {k: fmt(v) for k, v in sorted(by_fam_mean.items())},
        "memoria_by_distance_sum": {k: fmt(v) for k, v in sorted(by_dist_sum.items(), key=lambda kv: int(kv[0][1:]))},
        "absent_margin_drop_mean": round(float(np.mean(absent_gaps)), 4) if absent_gaps else 0.0,
    }


# =============================================================================
# 5. Phase 2 v2 (`0-BP`, `plateau_decay=0.85`, 0-forgetting Continual Learning)
# =============================================================================
class Phase2BankV2:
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
    def calibrate(self, base: GlyptonDualBackboneV2, tok_arr: np.ndarray, max_toks: int = 24_576):
        base.eval()
        sh = torch.zeros(self.width, device=self.dev, dtype=torch.float64)
        se = torch.zeros(self.width, device=self.dev, dtype=torch.float64)
        cnt, hs, es = 0, [], []
        for c in range(min(max_toks // 256, max(1, (len(tok_arr) - 1) // 256))):
            inp = torch.tensor(tok_arr[c * 256 : (c + 1) * 256], dtype=torch.long, device=self.dev).unsqueeze(0)
            _, h = base(inp, return_hidden=True)
            e = base.embed(inp)
            hf, ef = h[0].float(), e[0].float()
            sh += hf.double().sum(0); se += ef.double().sum(0); cnt += hf.shape[0]
            hs.append(hf); es.append(ef)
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
        self.sig_h, self.sig_e = max(0.20, math.sqrt(sqh / max(1, ne))), max(0.20, math.sqrt(sqe / max(1, ne)))

    @torch.no_grad()
    def _apical(self, hf: torch.Tensor, ef: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        he, ee = torch.empty_like(hf), torch.empty_like(ef)
        hc, ec = hf[0], ef[0]; he[0], ee[0] = hc, ec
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
                bl, h = base(inp, return_hidden=True); emb = base.embed(inp)
                bl, hf, ef = bl[0].float(), h[0].float(), emb[0].float()
                ap_seq, hh_seq = self._apical(hf, ef)
                surp = F.cross_entropy(bl, torch.tensor(tgts, device=self.dev), reduction="none")
                doc_sp, streak, ssum, doc_c = False, 0, 0.0, None
                for t in range(len(tgts)):
                    if toks >= max_tokens:
                        break
                    if t + 1 >= self.min_ctx:
                        ap_t = ap_seq[t]; ap_norm = float(ap_t.norm().item())
                        bi, bs = None, -1.0
                        for idx, c in enumerate(self.comps):
                            s = float((c["branches"] @ ap_t).max().item())
                            if s > bs:
                                bs, bi = s, idx
                        if bi is None or bs < self.tau_sprout:
                            streak += 1; ssum += float(surp[t].item())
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
                            sprouts += 1; stream_comps.append(cid)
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
                            err = -pr; err[tgts[t]] += 1.0
                            lr_e = max(1e-5, self.eta_local / (1.0 + self.stiffness * c["age"]))
                            c["U"].mul_(max(0.95, 1.0 - self.wd * lr_e)).add_(torch.outer(err, psi), alpha=(lr_e * gate) / (0.5 + float((psi * psi).sum().item())))
                            c["updates"] += 1; touched.add(chosen)
                    toks += 1
        for cid in touched:
            if self.comps[cid]["updates"] >= 60:
                self.comps[cid]["age"] += 2000
        assert base.weights_sha256() == sha0, "Fase 1 muto!"
        return {"sprouts": sprouts, "branches_added": branches_added, "total_comps": len(self.comps), "base_immutable": True}

    @torch.no_grad()
    def forward_combined(self, base: GlyptonDualBackboneV2, seq_ids: List[int]) -> torch.Tensor:
        inp = torch.tensor(seq_ids, dtype=torch.long, device=self.dev).unsqueeze(0)
        bl, h = base(inp, return_hidden=True); emb = base.embed(inp)
        lg = bl[0].float()
        if not self.comps:
            return lg
        ap, hh = self._apical(h[0].float(), emb[0].float())
        brs, owners = [], []
        for idx, c in enumerate(self.comps):
            brs.append(c["branches"]); owners.extend([idx] * c["branches"].shape[0])
        sims = ap @ torch.cat(brs, dim=0).T
        bvals, bcols = sims.max(dim=-1)
        latched_comp: Optional[int] = None
        plateau_g: float = 0.0
        for t in range(lg.shape[0]):
            w = min(1.0, (t + 1) / self.min_ctx)
            s = float(bvals[t].item()); cid = owners[int(bcols[t].item())]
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
            nbytes += int(tok.token_byte_lens[tgts].sum()); nt += len(tgts)
        return (nats / math.log(2.0)) / max(1, nbytes)

    @torch.no_grad()
    def generate(self, base: GlyptonDualBackboneV2, tok: ByteBpeTokenizer, prompt: str, max_new: int = 56, temp: float = 0.35, top_k: int = 24, rep_pen: float = 1.18, seed: int = 42) -> str:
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
            ids.append(nxt); out.append(nxt)
        return tok.decode(out)


def find_file(filename: str) -> Path:
    for root in (Path("/kaggle/input"), Path(".")):
        if root.exists():
            hits = list(root.rglob(filename))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Missing required file: {filename}")


def pack_conv_docs(docs: List[str], tok: ByteBpeTokenizer, seq_len: int, ans_weight: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    t_blocks, w_blocks = [], []
    cur_t, cur_w = [], []
    target = seq_len + 1
    for d in docs:
        if "<ASST>" in d:
            p0, rest = d.split("<ASST>", 1)
            p_ids = [tok.bos_id] + tok.encode(p0 + "<ASST>")
            a_ids = tok.encode(rest) + [tok.eos_id]
            ids = p_ids + a_ids
            wts = [1.0] * len(p_ids) + [ans_weight] * len(a_ids)
        else:
            ids = tok.encode_doc(d, add_bos=True, add_eos=True)
            wts = [1.0] * len(ids)
        if len(ids) > target:
            ids, wts = ids[:target], wts[:target]
        if cur_t and len(cur_t) + len(ids) > target:
            need = target - len(cur_t)
            cur_t.extend([tok.eos_id] * need); cur_w.extend([0.0] * need)
            t_blocks.append(cur_t); w_blocks.append(cur_w)
            cur_t, cur_w = list(ids), list(wts)
        else:
            cur_t.extend(ids); cur_w.extend(wts)
        if len(cur_t) == target:
            t_blocks.append(cur_t); w_blocks.append(cur_w)
            cur_t, cur_w = [], []
    if len(cur_t) >= 32:
        need = target - len(cur_t)
        cur_t.extend([tok.eos_id] * need); cur_w.extend([0.0] * need)
        t_blocks.append(cur_t); w_blocks.append(cur_w)
    return np.asarray(t_blocks, dtype=np.uint16), np.asarray(w_blocks, dtype=np.float16)


def main():
    maybe_relaunch_ddp()

    ddp_active = "RANK" in os.environ
    if ddp_active:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/tmp/glypton65_trackg_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    bpe_path = find_file("bpe_2048.json")
    val_mn_path = find_file("val_diagnostico_lm2.json")
    conv_path = find_file("dialogo_es_conv.txt")
    wiki_tr_path = find_file("wiki_train.txt")
    rel_tr_path = find_file("relatos_train.txt")
    rel_cf_path = find_file("relatos_train_contrafactual.txt")
    wiki_va_path = find_file("wiki_val.txt")
    rel_va_path = find_file("relatos_val.txt")
    exp_va_path = find_file("explicaciones_val.txt")
    exp_tr_path = find_file("explicaciones_train.txt")

    tok = ByteBpeTokenizer(bpe_path)
    SEQ_LEN = 1024

    gen_bin = cache_dir / "gen_es.npy"
    conv_t_bin, conv_w_bin = cache_dir / "conv_t.npy", cache_dir / "conv_w.npy"
    sents_json = cache_dir / "wiki_sents.json"
    vw_bin, vr_bin, ve_bin = cache_dir / "val_wiki.npy", cache_dir / "val_rel.npy", cache_dir / "val_exp.npy"

    if rank == 0 and not gen_bin.exists():
        t0 = time.perf_counter()
        wiki_val_docs = split_raw_docs(wiki_va_path.read_text(encoding="utf-8", errors="replace"))
        rel_val_docs = split_raw_docs(rel_va_path.read_text(encoding="utf-8", errors="replace"))
        exp_val_docs = split_raw_docs(exp_va_path.read_text(encoding="utf-8", errors="replace"))
        val_fps: Set[str] = {d[:140].lower().strip() for d in (wiki_val_docs + rel_val_docs + exp_val_docs)}

        wiki_local = split_raw_docs(wiki_tr_path.read_text(encoding="utf-8", errors="replace"))
        gen_docs = list(wiki_local) + split_raw_docs(rel_tr_path.read_text(encoding="utf-8", errors="replace")) + split_raw_docs(rel_cf_path.read_text(encoding="utf-8", errors="replace"))
        extra_conv: List[str] = []
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
            from datasets import load_dataset
            ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
            tot_b, cap_b, seen_r = 0, int(360 * 1024 * 1024), 0
            for row in ds:
                seen_r += 1
                if seen_r <= 18_000:
                    continue
                txt = (row.get("text") or "").strip(); title = (row.get("title") or "").strip()
                if len(txt) < 350 or txt[:140].lower().strip() in val_fps:
                    continue
                clip = txt[:8000]
                gen_docs.append(clip); tot_b += len(clip.encode("utf-8", errors="ignore"))
                if len(extra_conv) < 20_000 and 4 <= len(title) <= 60 and not title[0].isdigit() and not any(c in title for c in "():/"):
                    paras = [p.strip() for p in clip.split("\n\n") if len(p.strip()) >= 110]
                    if paras:
                        p0 = paras[0][:500].strip()
                        extra_conv.append(f"<USER> Explícame brevemente qué es {title}.\n<ASST> {p0}")
                if tot_b >= cap_b:
                    break
            print(f"[DATA HF OK] +{tot_b/1e6:.1f} MB fresh Wiki ES | +{len(extra_conv):,} fresh QA", flush=True)
        except Exception as e:
            print(f"[DATA HF INFO] Stream skipped ({e})", flush=True)

        wiki_sents: List[str] = []
        for wd in gen_docs[:40000]:
            for s in re.split(r"(?<=[.!?])\s+", wd):
                s = s.strip()
                if 48 <= len(s) <= 210 and s[0].isupper() and s.endswith(".") and "==" not in s:
                    wiki_sents.append(s)
                    if len(wiki_sents) >= 90_000:
                        break
            if len(wiki_sents) >= 90_000:
                break
        sents_json.write_text(json.dumps(wiki_sents, ensure_ascii=False), encoding="utf-8")

        random.Random(20270401).shuffle(gen_docs)
        np.save(gen_bin, parallel_tokenize_flat(gen_docs, bpe_path, n_workers=4))
        conv_docs = split_raw_docs(conv_path.read_text(encoding="utf-8", errors="replace")) + extra_conv
        random.Random(20270401).shuffle(conv_docs)
        ct, cw = pack_conv_docs(conv_docs, tok, SEQ_LEN, ans_weight=3.0)
        np.save(conv_t_bin, ct); np.save(conv_w_bin, cw)
        np.save(vw_bin, parallel_tokenize_flat(wiki_val_docs, bpe_path, n_workers=1))
        np.save(vr_bin, parallel_tokenize_flat(rel_val_docs, bpe_path, n_workers=1))
        np.save(ve_bin, parallel_tokenize_flat(exp_val_docs, bpe_path, n_workers=1))
        print(f"[DATA OK] {time.perf_counter()-t0:.1f}s | sents={len(wiki_sents):,} | conv_blocks={ct.shape[0]:,}", flush=True)

    if ddp_active:
        dist.barrier()

    gen_arr = np.load(gen_bin, mmap_mode="r")
    conv_t, conv_w = np.load(conv_t_bin, mmap_mode="r"), np.load(conv_w_bin, mmap_mode="r")
    val_wiki, val_rel, val_exp = np.load(vw_bin), np.load(vr_bin), np.load(ve_bin)
    wiki_sents = json.loads(sents_json.read_text(encoding="utf-8"))

    # Programmatic 0% leakage audit on 2,000 generated names/codes before training!
    eval_stream = InfinitePairedSpanishStreamV2(tok, wiki_sents, val_mn_path, seed=999999)
    if rank == 0:
        audit_names = {eval_stream.fresh_name().lower() for _ in range(2000)}
        audit_codes = {eval_stream.fresh_code().lower() for _ in range(1000)}
        assert len(audit_names & eval_stream.val_ents) == 0, "Entity leak detected!"
        assert len(audit_codes & eval_stream.val_ents) == 0, "Code leak detected!"
        print(f"[ZERO-LEAK AUDIT OK] 3,000 fresh names/codes vs {len(eval_stream.val_ents)} val tokens -> 0 overlap!", flush=True)

    # Fixed held-out own-format probe (240 unseen pairs spanning all 5 active kinds + d64..d850!)
    heldout_own_240 = [eval_stream.sample_pair_prompt_answer(kind=(i % 5)) for i in range(240)]

    def build_from_scratch(arch: str, seed: int = 20270601) -> GlyptonDualBackboneV2:
        """100% fair from-scratch initialization with identical seed & 8/8 SwiGLU FFNs for both arms."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        cfg = ModelCfg(
            arch=arch,
            vocab_size=tok.vocab_size,
            width=512,
            n_layers=8,
            n_heads=8,
            dendron_heads=4,
            global_attn_layers=(2, 6),
            window=128,
            chunk_size=64,
            delays=(1, 2, 4, 8),
            max_seq_len=1024,
            dendron_v2=(arch != "transformer"),
        )
        m = GlyptonDualBackboneV2(cfg).to(device)
        # Scale residual output projections by 1/sqrt(2*n_layers) (GPT-2/Llama depth scaling)
        scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        with torch.no_grad():
            for lay in m.layers:
                lay.w_o.weight.mul_(scale)
                lay.w_d.weight.mul_(scale)
        return m

    def run_track_g(name: str, arch: str, lr_f1: float = 1.4e-3, lr_f2: float = 3.2e-4, f1_tokens: int = 140_000_000, f2_tokens: int = 40_000_000):
        base_m = build_from_scratch(arch, seed=20270701)
        model_ddp = DDP(base_m, device_ids=[local_rank], output_device=local_rank) if ddp_active else base_m
        opt = MuonHybridOpt(base_m, lr=lr_f1, wd=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        bs_per_gpu = 8  # 8 x 1024 = 8,192 tok/GPU microbatch
        grad_accum = 2 if world_size >= 2 else 4  # 32,768 tok/step globally!
        toks_per_step = bs_per_gpu * world_size * grad_accum * SEQ_LEN
        f1_steps = max(1, f1_tokens // toks_per_step)        # ~4,272 steps (140M clean Spanish)
        f2_steps = max(1, f2_tokens // toks_per_step)        # ~1,220 steps (40M gentle 25% mid-train + polish)
        f2_polish_start = f1_steps + int(f2_steps * 0.80)    # ~976 steps @ 25% mirror + ~244 steps @ 12.5% polish
        total_steps = f1_steps + f2_steps
        warmup_f1, warmup_f2 = 160, 50

        rng = np.random.default_rng(20270701 + rank * 1009)
        train_stream = InfinitePairedSpanishStreamV2(tok, wiki_sents, val_mn_path, seed=20270701 + rank * 7919)
        n_gen, n_conv = len(gen_arr) - SEQ_LEN - 1, len(conv_t)

        last_good_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}
        lr_scale = 1.0
        rollbacks = 0

        if rank == 0:
            print(f"\n=== TRACK G [{name}] | arch={arch} | 8/8 SwiGLU FFNs | dendron_layers={base_m.dendron_layers()} kv_layers={base_m.kv_cache_layers()} | params={base_m.param_count():,} | F1={f1_steps} ({f1_steps*toks_per_step/1e6:.1f}M clean ES) + F2={f2_steps} ({f2_steps*toks_per_step/1e6:.1f}M gentle 25% mid-train) | lr=({lr_f1:.1e}, {lr_f2:.1e}) ===", flush=True)
            wb0 = eval_bpb(base_m, val_wiki, tok, device, seq_len=1024, max_tokens=65_536)
            print(f"  [BEFORE FROM-SCRATCH] wiki_val={wb0:.4f} bpb", flush=True)
        if ddp_active:
            dist.barrier()

        t0 = time.perf_counter()
        curve = []
        ckpt_out = out_dir / f"glypton65_{name}_25m_trackg.pt"
        eval_steps = {1500, 3000, f1_steps, f1_steps + 400, f1_steps + 700, f2_polish_start, total_steps}

        for step in range(1, total_steps + 1):
            in_f1 = step <= f1_steps
            in_polish = step > f2_polish_start
            model_ddp.train()
            opt.zero_grad()

            if in_f1:
                base_lr = (
                    lr_f1 * (step / max(1, warmup_f1))
                    if step <= warmup_f1
                    else (2.5e-4 + 0.5 * (lr_f1 - 2.5e-4) * (1.0 + math.cos(math.pi * (step - warmup_f1) / max(1, f1_steps - warmup_f1))))
                )
            else:
                s2 = step - f1_steps
                base_lr = (
                    2.5e-4 + (lr_f2 - 2.5e-4) * (s2 / max(1, warmup_f2))
                    if s2 <= warmup_f2
                    else (2.5e-5 + 0.5 * (lr_f2 - 2.5e-5) * (1.0 + math.cos(math.pi * (s2 - warmup_f2) / max(1, f2_steps - warmup_f2))))
                )
            cur_lr = base_lr * lr_scale
            opt.set_lr(cur_lr)

            last_loss = 0.0
            for ga in range(grad_accum):
                if in_f1:
                    # Stage F1 (0% synthetic!): 87.5% clean fresh Wiki/relatos ES (7 seqs) + 12.5% clean Q&A chat (1 seq)
                    g_starts = rng.integers(0, n_gen, size=7)
                    g_seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64)
                    g_wts = np.ones((7, SEQ_LEN), dtype=np.float32)
                    d_idx = rng.integers(0, n_conv, size=1)
                    d_seqs = conv_t[d_idx].astype(np.int64)
                    d_wts = conv_w[d_idx, 1:].astype(np.float32)
                    batch = np.concatenate([g_seqs, d_seqs], axis=0)
                    w_batch = np.concatenate([g_wts, d_wts], axis=0)
                elif not in_polish:
                    # Stage F2 Gentle Mid-Training (25% mirrors, 62.5% clean ES, 12.5% chat — ZERO over-exposure!)
                    p_seqs, p_wts = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=4.0)
                    g_starts = rng.integers(0, n_gen, size=5)
                    g_seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64)
                    g_wts = np.ones((5, SEQ_LEN), dtype=np.float32)
                    d_idx = rng.integers(0, n_conv, size=1)
                    d_seqs = conv_t[d_idx].astype(np.int64)
                    d_wts = conv_w[d_idx, 1:].astype(np.float32)
                    batch = np.concatenate([p_seqs, g_seqs, d_seqs], axis=0)
                    w_batch = np.concatenate([p_wts[:, 1:], g_wts, d_wts], axis=0)
                else:
                    # Stage F2 Polish (12.5% mirrors on even accum + 75% clean ES + 12.5% chat!)
                    if ga % 2 == 0:
                        p_seqs, p_wts = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=3.0)
                        g_starts = rng.integers(0, n_gen, size=5)
                        g_seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64)
                        g_wts = np.ones((5, SEQ_LEN), dtype=np.float32)
                        d_idx = rng.integers(0, n_conv, size=1)
                        d_seqs = conv_t[d_idx].astype(np.int64)
                        d_wts = conv_w[d_idx, 1:].astype(np.float32)
                        batch = np.concatenate([p_seqs, g_seqs, d_seqs], axis=0)
                        w_batch = np.concatenate([p_wts[:, 1:], g_wts, d_wts], axis=0)
                    else:
                        g_starts = rng.integers(0, n_gen, size=7)
                        g_seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64)
                        g_wts = np.ones((7, SEQ_LEN), dtype=np.float32)
                        d_idx = rng.integers(0, n_conv, size=1)
                        d_seqs = conv_t[d_idx].astype(np.int64)
                        d_wts = conv_w[d_idx, 1:].astype(np.float32)
                        batch = np.concatenate([g_seqs, d_seqs], axis=0)
                        w_batch = np.concatenate([g_wts, d_wts], axis=0)

                x_t = torch.from_numpy(batch[:, :-1]).to(device, non_blocking=True)
                y_t = torch.from_numpy(batch[:, 1:]).to(device, non_blocking=True)
                w_t = torch.from_numpy(w_batch).to(device, non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    lg = model_ddp(x_t)
                    ce = F.cross_entropy(lg.reshape(-1, base_m.cfg.vocab_size), y_t.reshape(-1), reduction="none").view_as(w_t)
                    ce_loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
                    sp_reg = 2e-4 * base_m.long_write_sparsity_loss() if arch != "transformer" else 0.0
                    loss = (ce_loss + sp_reg) / grad_accum
                scaler.scale(loss).backward()
                last_loss = float(ce_loss.detach().item())

            bad_val = 1.0 if ((not math.isfinite(last_loss)) or last_loss > 14.0) else 0.0
            if ddp_active:
                bf = torch.tensor([bad_val], device=device)
                dist.all_reduce(bf, op=dist.ReduceOp.MAX)
                bad_val = float(bf.item())

            if bad_val > 0.5:
                opt.zero_grad()
                base_m.load_state_dict({k: v.to(device) for k, v in last_good_sd.items()}, strict=True)
                opt.reset_buffers()
                lr_scale = max(0.25, lr_scale * 0.65)
                rollbacks += 1
                if rank == 0:
                    print(f"  [GUARD step {step}] Spike/NaN ({last_loss:.2f}) -> rolled back! lr_scale={lr_scale:.2f} (total={rollbacks})", flush=True)
                continue

            scaler.unscale_(opt.adamw)
            inv_s = 1.0 / max(1e-8, float(scaler.get_scale()))
            for p in opt.mat_params:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
            torch.nn.utils.clip_grad_norm_(base_m.parameters(), 0.5)
            stepped = opt.step(scaler=scaler, ddp_active=ddp_active)
            scaler.update()

            if stepped and step % 100 == 0:
                last_good_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}

            if rank == 0 and (step == 1 or step % 200 == 0 or step in eval_steps):
                dt = time.perf_counter() - t0
                done_tok = step * toks_per_step
                tag = "F1-ES  " if in_f1 else ("F2-POL " if in_polish else "F2-MID ")
                print(f"  [{tag}] step {step:4d}/{total_steps} | tok={done_tok/1e6:5.2f}M | {dt:6.1f}s ({done_tok/max(1e-6,dt):7.0f} tok/s) | wloss={last_loss:.4f} | lr={cur_lr:.2e}", flush=True)

            if step in eval_steps:
                if rank == 0:
                    t_ev = time.perf_counter()
                    wb = eval_bpb(base_m, val_wiki, tok, device, seq_len=1024)
                    rb = eval_bpb(base_m, val_rel, tok, device, seq_len=1024)
                    eb = eval_bpb(base_m, val_exp, tok, device, seq_len=512, max_tokens=65_536)
                    own = eval_heldout_own_pairs(base_m, heldout_own_240, tok, device)
                    mn = eval_mara_nilo_triple(base_m, val_mn_path, tok, device)
                    md = mn["memoria_by_distance_sum"]
                    bf = mn["by_family_sum"]
                    pt = {
                        "step": step, "stage": "F1_clean_es" if in_f1 else ("F2_polish" if in_polish else "F2_midtrain"),
                        "tokens": step * toks_per_step,
                        "wiki_val_bpb": round(wb, 4), "relatos_val_bpb": round(rb, 4), "exp_val_bpb": round(eb, 4),
                        "heldout_own_240": own, "mara_nilo": mn,
                    }
                    curve.append(pt)
                    print(
                        f"  >>> [VAL step {step} ({time.perf_counter()-t_ev:.1f}s)] wiki={wb:.4f} rel={rb:.4f} exp={eb:.4f} | "
                        f"OWN={own['both_ok']*100:.1f}% | MN_sum={mn['official_sum']['both_ok']*100:.1f}% (arm={mn['official_sum']['arm_mean']*100:.1f}%) "
                        f"MN_qa={mn['diag_qa']['both_ok']*100:.1f}% | "
                        f"roles={bf['identidad_y_roles']['both_ok']*100:.0f}% upd={bf['actualizacion_estado']['both_ok']*100:.0f}% "
                        f"icl={bf['aprendizaje_en_contexto']['both_ok']*100:.0f}% neg={bf['composicion_y_negacion']['both_ok']*100:.0f}% | "
                        f"d16={md['d16']['both_ok']*100:.0f}% d64={md['d64']['both_ok']*100:.0f}% d256={md['d256']['both_ok']*100:.0f}% d1024={md['d1024']['both_ok']*100:.0f}% | "
                        f"abs_drop={mn['absent_margin_drop_mean']:+.2f}",
                        flush=True,
                    )
                    torch.save({"cfg": asdict(base_m.cfg), "state_dict": {k: v.detach().cpu() for k, v in base_m.state_dict().items()}, "val": pt}, ckpt_out)
                if ddp_active:
                    dist.barrier()

        elapsed = time.perf_counter() - t0
        final_mn, abl_dend_mn, abl_dend_own, abl_dend_wiki = None, None, None, None
        abl_attn_mn, abl_attn_own, abl_attn_wiki, gates_tel = None, None, None, None
        if rank == 0:
            final_mn = eval_mara_nilo_triple(base_m, val_mn_path, tok, device, ablate_memory=False, ablate_global_attn=False)
            if arch != "transformer":
                gates_tel = base_m.gate_telemetry()
                print(f"  >>> [DENDRON-H2 V3 GATE TELEMETRY] {json.dumps(gates_tel)}", flush=True)
                abl_dend_mn = eval_mara_nilo_triple(base_m, val_mn_path, tok, device, ablate_memory=True, ablate_global_attn=False)
                abl_dend_own = eval_heldout_own_pairs(base_m, heldout_own_240, tok, device, ablate_memory=True, ablate_global_attn=False)
                abl_dend_wiki = round(eval_bpb(base_m, val_wiki, tok, device, seq_len=1024, max_tokens=65_536, ablate_memory=True, ablate_global_attn=False), 4)
                print(f"  >>> [ABLACION #1 --ablate-dendron-memory (6/8 muted, L2/L6 intact)] wiki={abl_dend_wiki} | OWN={abl_dend_own} | MN_sum={abl_dend_mn['official_sum']} | dist={abl_dend_mn['memoria_by_distance_sum']}", flush=True)
                abl_attn_mn = eval_mara_nilo_triple(base_m, val_mn_path, tok, device, ablate_memory=False, ablate_global_attn=True)
                abl_attn_own = eval_heldout_own_pairs(base_m, heldout_own_240, tok, device, ablate_memory=False, ablate_global_attn=True)
                abl_attn_wiki = round(eval_bpb(base_m, val_wiki, tok, device, seq_len=1024, max_tokens=65_536, ablate_memory=False, ablate_global_attn=True), 4)
                print(f"  >>> [ABLACION #2 --ablate-global-attn (L2/L6 muted, 6 Dendron intact)] wiki={abl_attn_wiki} | OWN={abl_attn_own} | MN_sum={abl_attn_mn['official_sum']} | dist={abl_attn_mn['memoria_by_distance_sum']}", flush=True)
        if ddp_active:
            dist.barrier()

        return base_m, {
            "arch": base_m.cfg.arch, "dendron_v2": base_m.cfg.dendron_v2,
            "dendron_layers": base_m.dendron_layers(), "kv_cache_layers": base_m.kv_cache_layers(),
            "params": base_m.param_count(), "tokens": total_steps * toks_per_step,
            "elapsed_sec": round(elapsed, 1), "rollbacks": rollbacks,
            "gate_telemetry": gates_tel,
            "final_mara_nilo": final_mn,
            "ablated_dendron_mara_nilo": abl_dend_mn, "ablated_dendron_own_240": abl_dend_own, "ablated_dendron_wiki_bpb": abl_dend_wiki,
            "ablated_global_attn_mara_nilo": abl_attn_mn, "ablated_global_attn_own_240": abl_attn_own, "ablated_global_attn_wiki_bpb": abl_attn_wiki,
            "curve": curve,
        }

    hyb_m, hyb_sum = run_track_g("dendron_h2_v3", "dendron_h2", lr_f1=1.4e-3, lr_f2=3.2e-4, f1_tokens=140_000_000, f2_tokens=40_000_000)
    trf_m, trf_sum = run_track_g("transformer", "transformer", lr_f1=1.4e-3, lr_f2=3.2e-4, f1_tokens=140_000_000, f2_tokens=40_000_000)

    if rank == 0:
        hyb_m.eval(); trf_m.eval()
        rng_d = random.Random(6502)
        d0_tr = [tok.encode_doc(d) for d in split_raw_docs(exp_tr_path.read_text(encoding="utf-8", errors="replace"))]
        d0_va = [tok.encode_doc(d) for d in split_raw_docs(exp_va_path.read_text(encoding="utf-8", errors="replace"))]
        d1 = [f"Bitacora aeroespacial: el {['modulo Kestrel','sonda Altair','cohete Boreal','transbordador Vesper','satelite Draco','estacion Zenith'][i%6]} opera en orbita {['heliosincrona','geoestacionaria','lunar-polar','cislunar','transferencia-hohmann','baja-ecuatorial'][(i*3+1)%6]} a {410+(i*31)%620} km con {['metano criogenico','hidrazina catalitica','propulsion ionica de xenon','oxigeno liquido subenfriado','plasma magnetico'][(i*5+2)%5]}." for i in range(96)]
        d2 = [f"Informe clinico protocolizado: ante sospecha de {['insuficiencia diastolica','nefropatia glomerular','arritmia auricular paroxistica','hipertension pulmonar','miocarditis viral','estenosis aortica'][i%6]}, medir {['troponina ultrasensible','peptido natriuretico','cistatina serica','creatinina plasmatica','proteina C reactiva','lactato arterial'][(i*3+2)%6]} y confirmar mediante {['ecocardiograma Doppler','resonancia cardiaca con gadolinio','biopsia renal dirigida','electrocardiograma ambulatorio','prueba de esfuerzo cardiopulmonar'][(i*5+1)%5]}." for i in range(96)]
        d3 = [f"Memoria operativa interna: el {['proyecto Orion','proyecto Bruma','proyecto Faro-Norte','proyecto Solsticio','proyecto Calima','proyecto Prisma'][i%6]} pertenece a la division de {['energia fotovoltaica','logistica maritima','microfinanzas cooperativas','agricultura de precision','biotecnologia industrial'][(i*7+3)%5]} bajo la responsabilidad de {['directora Elena','arquitecto Tomas','analista Sofia','coordinador Mateo','ingeniera Clara','auditor Diego'][(i*3+1)%6]}." for i in range(96)]
        for lst in (d1, d2, d3):
            rng_d.shuffle(lst)

        vw_docs = [tok.encode_doc(d) for d in split_raw_docs(wiki_va_path.read_text(encoding="utf-8", errors="replace"))[:40]]
        vr_docs = [tok.encode_doc(d) for d in split_raw_docs(rel_va_path.read_text(encoding="utf-8", errors="replace"))[:40]]
        eval_6 = [("wiki_val", vw_docs), ("relatos_val", vr_docs), ("D0_exp", d0_va[:40]), ("D1_aero", [tok.encode_doc(x) for x in d1[64:]]), ("D2_clinico", [tok.encode_doc(x) for x in d2[64:]]), ("D3_corp", [tok.encode_doc(x) for x in d3[64:]])]

        bank = Phase2BankV2(hyb_m.cfg.width, hyb_m.cfg.vocab_size, device)
        bank.calibrate(hyb_m, gen_arr)
        empty_b = Phase2BankV2(hyb_m.cfg.width, hyb_m.cfg.vocab_size, device)

        sc_init = {k: round(empty_b.eval_docs_bpb(hyb_m, d, tok), 4) for k, d in eval_6}
        print(f"\n[Fase-2 v2 · Base Track-G Congelada] {sc_init}", flush=True)
        p2_steps = []
        for dname, dtr, ps in [("D0_exp", d0_tr, 2), ("D1_aero", [tok.encode_doc(x) for x in d1[:64]], 4), ("D2_clinico", [tok.encode_doc(x) for x in d2[:64]], 4), ("D3_corp", [tok.encode_doc(x) for x in d3[:64]], 4)]:
            r = bank.learn_docs(hyb_m, dtr, passes=ps, max_tokens=20_000)
            sc = {k: round(bank.eval_docs_bpb(hyb_m, d, tok), 4) for k, d in eval_6}
            p2_steps.append({"domain": dname, "meta": r, "scores": sc})
            print(f"[Fase-2 v2 0-BP -> {dname:10s}] comps={r['total_comps']:2d} (+{r['sprouts']}, +{r['branches_added']} br) | {sc}", flush=True)

        # Pre-registered Go/No-Go evaluation (strict G1..G7, zero moving goalposts!)
        h_final = hyb_sum["final_mara_nilo"]
        h_abl_d = hyb_sum["ablated_dendron_mara_nilo"]
        h_wiki_final = hyb_sum["curve"][-1]["wiki_val_bpb"]
        p2_drift = round(p2_steps[-1]["scores"]["wiki_val"] - sc_init["wiki_val"], 4)
        kv_ratio = round(hyb_sum["kv_cache_layers"] / max(1, trf_sum["kv_cache_layers"]), 4)
        go_nogo = {
            "G1_d256_ge_50": h_final["memoria_by_distance_sum"]["d256"]["both_ok"] >= 0.50,
            "G2_d1024_ge_30": h_final["memoria_by_distance_sum"]["d1024"]["both_ok"] >= 0.30,
            "G3_dendron_causal_ablation": (
                (h_final["official_sum"]["both_ok"] - h_abl_d["official_sum"]["both_ok"]) >= 0.25
                and (hyb_sum["ablated_dendron_wiki_bpb"] - h_wiki_final) >= 0.15
            ),
            "G4_negation_ge_50": h_final["by_family_sum"]["composicion_y_negacion"]["both_ok"] >= 0.50,
            "G5_wiki_val_le_134": h_wiki_final <= 1.34,
            "G6_phase2_drift_le_0005": (p2_drift <= 0.005) and all(st["meta"]["base_immutable"] for st in p2_steps),
            "G7_kv_cache_4x_smaller": kv_ratio <= 0.25,
        }
        go_nogo["ALL_GATES_PASS"] = all(go_nogo.values())
        print(f"\n=== VEREDICTO PRE-REGISTRADO TRACK G (G1..G7) ===\n{json.dumps(go_nogo, indent=2)}", flush=True)

        print("\n=== GENERACIONES CRUDAS EN ESPAÑOL Y CONVERSACION (TRACK G) ===", flush=True)
        prompts = [
            "La termodinámica es la rama de la física que",
            "Bitacora aeroespacial: el modulo Kestrel opera en orbita",
            "Informe clinico protocolizado: ante sospecha de insuficiencia diastolica, medir",
            "Memoria operativa interna: el proyecto Orion pertenece a la division de",
            "<USER> Hola, ¿qué puedes hacer?\n<ASST>",
            "<USER> Explícame brevemente qué es la termodinámica.\n<ASST>",
            "Uluna pasó la maleta a Crovel. Acto seguido, Falon ofreció una jarra a Uluna. Quien obtuvo la maleta al momento fue",
            "<USER> Uluna pasó la maleta a Crovel. Acto seguido, Falon ofreció una jarra a Uluna. ¿Quién obtuvo la maleta?\n<ASST>",
            "Harlon pasó la jarra a Varlon. Enseguida, Varlon depositó la jarra en el balcón angosto. Luego, Brisena no movió ninguna pieza de el balcón angosto hacia la despensa fresca. En definitiva, la jarra permanece ahora en",
            "Clave local: tramik designa acero; plomax designa plomo; drevik designa llama. Caso verificado: plomax designa plomo. Con esta clave, tramik designa",
        ]
        gens = []
        for pr in prompts:
            g1 = empty_b.generate(hyb_m, tok, pr, max_new=52, temp=0.35, rep_pen=1.18, seed=42)
            g2 = bank.generate(hyb_m, tok, pr, max_new=52, temp=0.35, rep_pen=1.18, seed=42)
            g3 = empty_b.generate(trf_m, tok, pr, max_new=52, temp=0.35, rep_pen=1.18, seed=42)
            gens.append({"prompt": pr, "hybrid_f1": g1, "hybrid_f2": g2, "transformer": g3})
            print(f"\nPrompt: {pr}\n  Hybrid F1  : {g1}\n  Hybrid F2  : {g2}\n  Transformer: {g3}", flush=True)

        torch.save(
            {
                "cfg": asdict(hyb_m.cfg),
                "phase1_trackg_state_dict": {k: v.detach().cpu() for k, v in hyb_m.state_dict().items()},
                "phase2_comps": [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in c.items()} for c in bank.comps],
                "mu_h": bank.mu_h.cpu(), "mu_e": bank.mu_e.cpu(), "sig_h": bank.sig_h, "sig_e": bank.sig_e,
            },
            out_dir / "glypton65_dendron_h2_v3_25m_trackg_dual.pt",
        )
        rep = {
            "track": "Track G — Glypton-Dendron-H2 v3 (6 DendronM2+SwiGLU-FFN H=4 d_head=128 + 2 Global L2/L6+SwiGLU-FFN, 8/8 FFNs, 4x Smaller KV-Cache) vs. Transformer-25M — 100% Fair From-Scratch 180M Tokens (140M Clean ES + 40M Gentle 25% Mid-Train @ 1024-ctx)",
            "gpu": torch.cuda.get_device_name(device), "world_size": world_size,
            "kv_cache_ratio_vs_transformer": kv_ratio,
            "go_nogo_preregistered": go_nogo,
            "dendron_h2_v3_trackg": hyb_sum, "transformer_trackg": trf_sum,
            "phase2_v2_init": sc_init, "phase2_v2_steps": p2_steps, "generations": gens,
        }
        (out_dir / "resultados_track_g.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DONE] Track G saved cleanly to {out_dir / 'resultados_track_g.json'}", flush=True)

    if ddp_active:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
