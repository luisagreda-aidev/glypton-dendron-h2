#!/usr/bin/env python3
"""
Glypton-Dendron-H2 — TRACK H: Rigorous Paired 150M Scaling Benchmark on RTX 4090
================================================================================
Parameter-matched 6x scale-up from Paper II (25.5M -> 152M) powered by the fused
3-stage OpenAI Triton WY Gated DeltaNet kernel (beta in (0, 2)) + BF16 + Phase2BankV3.

Paired Arms (100% From-Scratch, Identical Seed, Identical BPE-2048 & 250M Tokens Each):
  - Dendron-H2-150M (152.4M params): 9 DendronM2+SwiGLU (H=8, dh=128, fused Triton-TF32)
    + 3 Global RoPE+SwiGLU at layers (3, 7, 11) -> EXACT 0.25x KV-cache vs Transformer!
  - Transformer-150M (152.0M params): 12 Global RoPE+SwiGLU (H=16, dh=64, Flash/SDPA)
    -> 1.00x KV-cache baseline.

Native Context & Curriculum (SEQ_LEN = 2048, 250M Tokens per Model = 500M Total):
  - Stage H1 (0 -> 190M tok, 76%): 100% clean Spanish (87.5% fresh HF Wikipedia ES +
    local Wiki/Relatos, <1 epoch, + 12.5% Spanish <USER>/<ASST> dialogue). Zero synthetic!
  - Stage H2 (190M -> 250M tok, 24%): Gentle 25% on-the-fly counterfactual mirrors
    (0% entity/code overlap with val_diagnostico_lm2.json asserted before step 1),
    spanning roles, long-distance d64..d1800, multi-hop state updates, 6-form negation,
    random-position KV ICL, and absent-info calibration + final 20% clean Spanish polish.

Full Audited Verification Suite Emitted to `results/resultados_track_h_150m.json`:
  1. Held-out Spanish BPB (wiki_val, relatos_val, explicaciones_val) across training curve
  2. Full 800-pair + absent-info `val_diagnostico_lm2.json` (all 6 families + d16..d1024)
  3. Native 2048-ctx held-out long-distance probe (`d16, d256, d1024, d1800`)
  4. Exact Paired Statistical Significance (two-sided exact McNemar p + 95% Wilson CIs)
  5. Dual Causal Ablation on Dendron-H2-150M (mute 9 Dendron layers vs mute 3 Global Attn)
  6. Gate Telemetry across all 9 Dendron layers x 8 heads
  7. Phase-2 0-BP Continual Learning: Phase2BankV2 vs Phase2BankV3 side-by-side on frozen
     152M Dendron-H2 backbone (SHA-256 base immutability, open-domain drift, false latches)
  8. Real 152M BF16 CUDA Throughput & KV-Cache Scaling Benchmark (L=512..8192)
  9. Raw Spanish & Conversational Generations (Dendron F1, Dendron+Phase2V3, Transformer)
 10. Pre-registered Track H Go/No-Go Verifier (H1..H8)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from glypton_dendron_h2 import (
    HAS_TRITON,
    ByteBpeTokenizer,
    GlyptonDualBackboneV2,
    ModelCfg,
    MuonHybridOpt,
    Phase2BankV2,
    Phase2BankV3,
    exact_mcnemar,
    split_raw_docs,
    wilson_ci95,
)


# =============================================================================
# 1. Parallel BPE-2048 Tokenization Helpers
# =============================================================================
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
            cur_t.extend([tok.eos_id] * need)
            cur_w.extend([0.0] * need)
            t_blocks.append(cur_t)
            w_blocks.append(cur_w)
            cur_t, cur_w = list(ids), list(wts)
        else:
            cur_t.extend(ids)
            cur_w.extend(wts)
        if len(cur_t) == target:
            t_blocks.append(cur_t)
            w_blocks.append(cur_w)
            cur_t, cur_w = [], []
    if len(cur_t) >= 32:
        need = target - len(cur_t)
        cur_t.extend([tok.eos_id] * need)
        cur_w.extend([0.0] * need)
        t_blocks.append(cur_t)
        w_blocks.append(cur_w)
    return np.asarray(t_blocks, dtype=np.uint16), np.asarray(w_blocks, dtype=np.float16)


# =============================================================================
# 2. On-The-Fly Infinite Counterfactual Mirror Stream v3 (Native 2048-ctx!)
#    - Zero overlap with val_diagnostico_lm2.json (asserted programmatically!)
#    - Extends long-distance curriculum up to d1800 (fitting natively in 2048)
# =============================================================================
class InfinitePairedSpanishStreamV3:
    def __init__(self, tok: ByteBpeTokenizer, wiki_sents: List[str], val_json_path: Path, seed: int):
        self.tok = tok
        self.wiki_sents = wiki_sents
        self._sent_tok_len: Dict[int, int] = {}
        self.rng = random.Random(seed)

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
        if target_tokens <= 0 or not self.wiki_sents:
            return ""
        n_sents = len(self.wiki_sents)
        idx = self.rng.randint(0, max(0, n_sents - 1))
        parts: List[str] = []
        cur_toks = 0
        for _ in range(180):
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

    def sample_distance_pair(self, fill_toks: int) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        """Explicit fixed-distance mirror pair for clean d16 / d256 / d1024 / d1800 evaluation."""
        r = self.rng
        n1, n2, n3 = self.fresh_names(3)
        o = r.choice(self.objs)
        oc = o[0].upper() + o[1:]
        sec = r.choice(self.sec_objs)
        passive = r.random() < 0.5
        ask_recv = r.random() < 0.5
        if passive:
            ta, tb = r.choice(self.passive_forms)
            ea, eb = ta.format(o=o, oc=oc, g=n1, r=n2), tb.format(o=o, oc=oc, g=n1, r=n2)
        else:
            v = r.choice(self.active_verbs)
            ea, eb = f"{n1} {v} {o} a {n2}.", f"{n2} {v} {o} a {n1}."
        mid = (self.wiki_fill_tokens(fill_toks) + " ") if fill_toks > 0 else ""
        decoy = r.choice([
            f"Enseguida, {n3} le mostró {sec} a {n1}.",
            f"Poco después, {n3} saludó a {n1}.",
            f"A continuación, {n3} ofreció {sec} a {n1}.",
            f"Más adelante, {n3} conversó brevemente con {n1}.",
        ])
        ans_a, ans_b = (f" {n2}", f" {n1}") if ask_recv else (f" {n1}", f" {n2}")
        q = (
            r.choice([f"Quien recibió {o} fue", f"Quien obtuvo {o} fue", f"El destinatario de {o} fue"])
            if ask_recv
            else r.choice([f"Quien entregó {o} fue", f"Quien pasó {o} fue", f"El remitente de {o} fue"])
        )
        return (f"{ea} {mid}{decoy} {q}", ans_a), (f"{eb} {mid}{decoy} {q}", ans_b)

    def sample_pair_prompt_answer(self, kind: Optional[int] = None, max_tokens_budget: int = 1920) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        r = self.rng
        if kind is None:
            kind = r.choices([0, 1, 2, 3, 4, 5], weights=[8, 25, 12, 26, 24, 5])[0]

        if kind in (0, 1):
            n1, n2, n3 = self.fresh_names(3)
            o = r.choice(self.objs)
            oc = o[0].upper() + o[1:]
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
                # 4-tier log-uniform curriculum spanning d64, d256, d1024, AND native d1800!
                max_fill = max(0, max_tokens_budget - 105)
                if max_fill >= 1200:
                    tier = r.choices([0, 1, 2, 3], weights=[20, 25, 30, 25])[0]
                elif max_fill >= 540:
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
                elif tier == 2:
                    hi = min(980, max_fill)
                    fill_toks = r.randint(min(520, hi), hi)
                else:
                    hi = min(1760, max_fill)
                    fill_toks = r.randint(min(1150, hi), hi)
                if fill_toks > 0:
                    mid = self.wiki_fill_tokens(fill_toks) + " "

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
            o = r.choice(self.objs)
            pl = r.choice(self.places)
            v1, v2 = r.choice(self.active_verbs), r.choice(self.active_verbs)
            mid_cap = min(260, max(0, max_tokens_budget - 120))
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
            q = r.choice([
                f"Actualmente, el poseedor de {o} es",
                f"Quien tiene ahora {o} es",
                f"El dueño vigente de {o} es",
                f"<USER> Después de los cambios, ¿quién posee ahora {o}?\n<ASST>",
            ])
            return (f"{sa} {q}", f" {n2}"), (f"{sb} {q}", f" {n1}")

        elif kind == 3:
            sub = r.choices([0, 1, 2, 3, 4, 5], weights=[24, 16, 14, 10, 10, 26])[0]
            if sub == 0:
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                p1, p2 = r.sample(self.places, 2)
                v = r.choice(self.active_verbs)
                dep = r.choice(["dejó", "depositó", "colocó", "guardó", "almacenó"])
                base = f"{n1} {v} {o} a {n2}. Enseguida, {n2} {dep} {o} en {p1}."
                extra = (" " + self.wiki_fill_tokens(r.randint(20, min(90, max_tokens_budget - 110)))) if (max_tokens_budget >= 150 and r.random() < 0.35) else ""
                aff, neg = r.choice([
                    (f"Luego, {n3} trasladó todos los objetos de {p1} hacia {p2}.", f"Luego, {n3} no trasladó ningún objeto de {p1} hacia {p2}."),
                    (f"Luego, {n3} movió todas las piezas de {p1} hacia {p2}.", f"Luego, {n3} no movió ninguna pieza de {p1} hacia {p2}."),
                    (f"Después, {n3} llevó cada artículo de {p1} a {p2}.", f"Después, {n3} no llevó ningún artículo de {p1} a {p2}."),
                    (f"Más tarde, {n3} cambió el contenido de {p1} a {p2}.", f"Más tarde, {n3} nunca cambió el contenido de {p1} a {p2}."),
                    (f"Posteriormente, {n3} reubicó los bienes desde {p1} hasta {p2}.", f"Posteriormente, {n3} decidió no reubicar los bienes desde {p1} hasta {p2}."),
                    (f"Al final, {n3} retiró los objetos de {p1} y los puso en {p2}.", f"Al final, {n3} evitó retirar los objetos de {p1} hacia {p2}."),
                ])
                q = r.choice([
                    f"En definitiva, {o} permanece ahora en",
                    f"Por tanto, {o} sigue ahora en",
                    f"Actualmente {o} está en",
                    f"<USER> ¿En qué lugar se encuentra finalmente {o}?\n<ASST>",
                ])
                return (f"{base}{extra} {aff} {q}", f" {p2}"), (f"{base}{extra} {neg} {q}", f" {p1}")
            elif sub == 1:
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                p1, p2 = r.sample(self.places, 2)
                dep = r.choice(["guardó", "depositó", "dejó"])
                base_a = f"{n1} {dep} {o} en {p1}. Luego, {n2} no movió ningún objeto desde {p1} hacia {p2}."
                base_b = f"{n1} {dep} {o} en {p2}. Luego, {n2} no movió ningún objeto desde {p2} hacia {p1}."
                q = r.choice([f"Por consiguiente, {o} continúa en", f"En conclusión, {o} sigue guardado en", f"<USER> ¿Dónde permanece {o}?\n<ASST>"])
                return (f"{base_a} {q}", f" {p1}"), (f"{base_b} {q}", f" {p2}")
            elif sub == 2:
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                v1, v2 = r.choice(self.active_verbs), r.choice(self.active_verbs)
                base = f"{n1} {v1} {o} a {n2}."
                aff = f"Más tarde, {n2} sí {v2} {o} a {n3}."
                neg = f"Más tarde, {n2} no {v2} {o} a {n3}."
                q = r.choice([f"Por tanto, quien tiene ahora {o} es", f"Al final, el poseedor de {o} es", f"<USER> ¿Quién tiene actualmente {o}?\n<ASST>"])
                return (f"{base} {aff} {q}", f" {n3}"), (f"{base} {neg} {q}", f" {n2}")
            elif sub == 3:
                n1, n2 = self.fresh_names(2)
                o = r.choice(self.objs)
                p1, p2 = r.sample(self.places, 2)
                base = f"Inicialmente, {n1} ubicó {o} en {p1}."
                aff = f"Estaba previsto que {n2} trasladara {o} a {p2}, y efectivamente cumplió el traslado hacia {p2}."
                neg = f"Estaba previsto que {n2} trasladara {o} a {p2}, pero finalmente {n2} canceló el traslado y no lo sacó de {p1}."
                q = r.choice([f"En consecuencia, {o} se halla en", f"<USER> ¿Dónde quedó {o} al terminar?\n<ASST>"])
                return (f"{base} {aff} {q}", f" {p2}"), (f"{base} {neg} {q}", f" {p1}")
            elif sub == 4:
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                act = r.choice(["firmó por", "validó", "registró", "autorizó", "entregó"])
                if r.random() < 0.5:
                    return (f"{n1} sí {act} {o}; {n2} no {act} {o}. Quien {act} {o} fue", f" {n1}"), (f"{n1} no {act} {o}; {n2} sí {act} {o}. Quien {act} {o} fue", f" {n2}")
                return (f"Ni {n1} ni {n3} tocaron {o}; solamente {n2} tomó {o}. Quien tomó {o} fue", f" {n2}"), (f"Ni {n2} ni {n3} tocaron {o}; solamente {n1} tomó {o}. Quien tomó {o} fue", f" {n1}")
            else:
                n1, n2, n3 = self.fresh_names(3)
                o = r.choice(self.objs)
                pl = r.choice(self.places)
                v = r.choice(self.active_verbs)
                intro = r.choice([
                    f"{n1} llevó {o} hacia {pl} con la idea de reunirse con {n2}.",
                    f"{n1} transportó {o} hasta {pl} pensando en encontrarse con {n2}.",
                    f"{n1} acudió a {pl} llevando {o} para ver a {n2}.",
                ])
                c1, c2 = r.choice([
                    (f"Al llegar, {n1} sí {v} {o} a {n2} y jamás a {n3}.", f"Al llegar, {n1} jamás {v} {o} a {n2} y sí a {n3}."),
                    (f"Finalmente, {n1} sí {v} {o} a {n2} y nunca a {n3}.", f"Finalmente, {n1} no {v} {o} a {n2}, sino a {n3}."),
                    (f"Al reunirse, {n1} optó por pasar {o} a {n2} y no a {n3}.", f"Al reunirse, {n1} evitó pasar {o} a {n2} y lo entregó a {n3}."),
                ])
                q = r.choice([f"De este modo, quien guarda {o} es", f"En consecuencia, quien conserva {o} es", f"Por tanto, quien tiene {o} es", f"<USER> ¿Quién guarda finalmente {o}?\n<ASST>"])
                return (f"{intro} {c1} {q}", f" {n2}"), (f"{intro} {c2} {q}", f" {n3}")

        elif kind == 4:
            sub = r.choices([0, 1, 2, 3], weights=[30, 25, 30, 15])[0]
            if sub == 0:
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
                    return (f"{table} <USER> Según la clave anterior, ¿qué {rel_w} {ks[i_a]}?\n<ASST>", f" {vs[i_a]}"), (f"{table} <USER> Según la clave anterior, ¿qué {rel_w} {ks[i_b]}?\n<ASST>", f" {vs[i_b]}")
                return (f"{table} {q_pre} {ks[i_a]} {rel_w}", f" {vs[i_a]}"), (f"{table} {q_pre} {ks[i_b]} {rel_w}", f" {vs[i_b]}")
            elif sub == 1:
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
                return (f"{hdr} {ea}. Verificación: {ks[i_ver]} {rel_w} {vs[i_ver]}. Con esta clave, {ks[i_q]} {rel_w}", f" {vs[i_q]}"), (f"{hdr} {eb}. Verificación: {ks[i_ver]} {rel_w} {vs_b[i_ver]}. Con esta clave, {ks[i_q]} {rel_w}", f" {vs_b[i_q]}")
            elif sub == 2:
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
                    return (f"{hdr} {entries}. {demo} {concl} {ks[i_a]} {rel_w}", f" {vs[i_a]}"), (f"{hdr} {entries}. {demo} {concl} {ks[i_b]} {rel_w}", f" {vs[i_b]}")
                vs_b = list(vs)
                vs_b[i_a], vs_b[i_b] = vs_b[i_b], vs_b[i_a]
                entries_b = "; ".join(f"{k} {sep} {v}" for k, v in zip(ks, vs_b))
                return (f"{hdr} {entries}. {demo} {concl} {ks[i_a]} {rel_w}", f" {vs[i_a]}"), (f"{hdr} {entries_b}. {demo} {concl} {ks[i_a]} {rel_w}", f" {vs_b[i_a]}")
            else:
                a1, b1, a2, b2, a3, b3 = self.fresh_names(6)
                o1, o2, o3 = r.sample(self.objs, 3)
                rel = r.choice(["guía a", "acompaña a", "asiste a", "respalda a", "sigue a", "ayuda a"])
                if r.random() < 0.5:
                    pre = f"Caso: {a1} {rel} {b1} con {o1} => {b1}. Caso: {a2} {rel} {b2} con {o2} => {b2}."
                    return (f"{pre} Caso: {a3} {rel} {b3} con {o3} =>", f" {b3}"), (f"{pre} Caso: {b3} {rel} {a3} con {o3} =>", f" {a3}")
                pre = f"Caso: {a1} {rel} {b1} con {o1} => {a1}. Caso: {a2} {rel} {b2} con {o2} => {a2}."
                return (f"{pre} Caso: {a3} {rel} {b3} con {o3} =>", f" {a3}"), (f"{pre} Caso: {b3} {rel} {a3} con {o3} =>", f" {b3}")
        else:
            n1, n2 = self.fresh_names(2)
            o = r.choice(self.objs)
            pl = r.choice(self.places)
            v = r.choice(self.active_verbs)
            pa = f"{n1} {v} {o} a {n2} en {pl}. <USER> ¿Quién recibió {o}?\n<ASST>"
            pb = f"{n1} y {n2} coincidieron brevemente en {pl}, pero nadie registró qué ocurrió con {o}. <USER> ¿Quién recibió {o}?\n<ASST>"
            ans_b = r.choice([
                " No hay información suficiente en el texto para determinarlo",
                " No se menciona quién recibió el objeto en el texto",
            ])
            return (pa, f" {n2}"), (pb, ans_b)

    def sample_paired_blocks(self, n_pairs: int, seq_len: int, ans_weight: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
        target = seq_len + 1
        t_rows = np.full((2 * n_pairs, target), self.tok.eos_id, dtype=np.int64)
        w_rows = np.zeros((2 * n_pairs, target), dtype=np.float32)

        for i in range(n_pairs):
            ta: List[int] = []
            wa: List[float] = []
            tb: List[int] = []
            wb: List[float] = []
            tries = 0
            while tries < 36:
                tries += 1
                rem = target - max(len(ta), len(tb))
                if rem < 64:
                    break
                k_pick = None if len(ta) > 0 else (1 if self.rng.random() < 0.42 else None)
                (pa, aa), (pb, ab) = self.sample_pair_prompt_answer(kind=k_pick, max_tokens_budget=rem - 12)
                pa_ids = [self.tok.bos_id] + self.tok.encode(pa)
                aa_ids = self.tok.encode(aa + ".") + [self.tok.eos_id]
                pb_ids = [self.tok.bos_id] + self.tok.encode(pb)
                ab_ids = self.tok.encode(ab + ".") + [self.tok.eos_id]
                need_max = max(len(pa_ids) + len(aa_ids), len(pb_ids) + len(ab_ids))
                if need_max > rem:
                    if len(ta) > 0:
                        break
                    continue
                ta.extend(pa_ids)
                wa.extend([1.0] * len(pa_ids))
                ta.extend(aa_ids)
                wa.extend([ans_weight] * len(aa_ids))
                tb.extend(pb_ids)
                wb.extend([1.0] * len(pb_ids))
                tb.extend(ab_ids)
                wb.extend([ans_weight] * len(ab_ids))
                if max(len(ta), len(tb)) >= target - 64:
                    break

            la, lb = min(len(ta), target), min(len(tb), target)
            t_rows[2 * i, :la] = ta[:la]
            w_rows[2 * i, :la] = wa[:la]
            t_rows[2 * i + 1, :lb] = tb[:lb]
            w_rows[2 * i + 1, :lb] = wb[:lb]

        return t_rows, w_rows


# =============================================================================
# 3. Exact Right-Padded BF16 Batched Evaluators (with per-pair vectors for McNemar!)
# =============================================================================
@torch.no_grad()
def eval_bpb(
    model: nn.Module,
    tok_arr: np.ndarray,
    tok: ByteBpeTokenizer,
    device: torch.device,
    seq_len: int = 2048,
    max_tokens: int = 262_144,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> float:
    model.eval()
    use_bf16 = device.type == "cuda"
    n_seqs = min(len(tok_arr) - 1, max_tokens) // seq_len
    tot_nats, tot_bytes = 0.0, 0
    bs = 4 if seq_len >= 2048 else 8
    for s0 in range(0, n_seqs, bs):
        s1 = min(s0 + bs, n_seqs)
        xs = np.stack([tok_arr[k * seq_len : (k + 1) * seq_len] for k in range(s0, s1)]).astype(np.int64)
        ys = np.stack([tok_arr[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(s0, s1)]).astype(np.int64)
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(x_t, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
        tot_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_t.reshape(-1), reduction="sum").item())
        tot_bytes += int(tok.token_byte_lens[ys].sum())
    return (tot_nats / math.log(2.0)) / max(1, tot_bytes)


@torch.no_grad()
def score_candidates_batched(
    model: nn.Module,
    tok: ByteBpeTokenizer,
    device: torch.device,
    items: List[Tuple[str, str]],
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> List[Tuple[float, float]]:
    model.eval()
    use_bf16 = device.type == "cuda"
    max_len = model.cfg.max_seq_len
    encoded = []
    for idx, (prompt, cand) in enumerate(items):
        p_ids = tok.encode_doc(prompt, add_bos=True, add_eos=False)
        c_ids = tok.encode(cand)
        full = (p_ids + c_ids)[-max_len:]
        encoded.append((len(full), idx, full, len(c_ids)))
    encoded.sort(key=lambda t: t[0])
    results: List[Tuple[float, float]] = [(0.0, 0.0)] * len(items)
    pos, n = 0, len(encoded)
    while pos < n:
        cur_max_l = encoded[min(n - 1, pos + 7)][0]
        bs = 2 if cur_max_l > 1200 else (4 if cur_max_l > 600 else (8 if cur_max_l > 300 else 16))
        chunk = encoded[pos : pos + bs]
        pos += len(chunk)
        max_inp = max(len(t[2]) - 1 for t in chunk)
        inp = torch.full((len(chunk), max_inp), tok.eos_id, dtype=torch.long, device=device)
        for bi, (_, _, full, _) in enumerate(chunk):
            L = len(full) - 1
            inp[bi, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(inp, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn).float()
        for bi, (_, orig_idx, full, clen) in enumerate(chunk):
            start_p = len(full) - 1 - clen
            lp = F.log_softmax(lg[bi, start_p : start_p + clen], dim=-1)
            tgt = torch.tensor(full[len(full) - clen :], dtype=torch.long, device=device)
            s = float(lp[torch.arange(clen, device=device), tgt].sum().item())
            results[orig_idx] = (s, s / max(1, clen))
    return results


@torch.no_grad()
def eval_pair_list(
    model: nn.Module,
    pairs: List[Tuple[Tuple[str, str], Tuple[str, str]]],
    tok: ByteBpeTokenizer,
    device: torch.device,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> Tuple[Dict, List[bool]]:
    items: List[Tuple[str, str]] = []
    for (pa, aa), (pb, ab) in pairs:
        items.extend([(pa, aa), (pa, ab), (pb, ab), (pb, aa)])
    scores = score_candidates_batched(model, tok, device, items, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
    arm_ok, both_ok, same_c = 0, 0, 0
    vec: List[bool] = []
    for i in range(len(pairs)):
        sa_e, sa_r = scores[4 * i][0], scores[4 * i + 1][0]
        sb_e, sb_r = scores[4 * i + 2][0], scores[4 * i + 3][0]
        ra, rb = (sa_e > sa_r), (sb_e > sb_r)
        arm_ok += int(ra) + int(rb)
        ok_b = bool(ra and rb)
        both_ok += int(ok_b)
        same_c += int(ra != rb)
        vec.append(ok_b)
    n = max(1, len(pairs))
    ci = wilson_ci95(both_ok, n)
    return {
        "n_pairs": n,
        "arm_mean": round(arm_ok / (2 * n), 4),
        "both_ok": round(both_ok / n, 4),
        "ci95": list(ci),
        "same_choice": round(same_c / n, 4),
    }, vec


@torch.no_grad()
def eval_mara_nilo_full(
    model: nn.Module,
    val_json_path: Path,
    tok: ByteBpeTokenizer,
    device: torch.device,
    max_pairs: Optional[int] = None,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> Tuple[Dict, Dict[str, List[bool]]]:
    raw = json.loads(val_json_path.read_text(encoding="utf-8"))
    pairs = raw.get("pairs", raw)
    if max_pairs is not None:
        pairs = pairs[:max_pairs]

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

    scores = score_candidates_batched(model, tok, device, items, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)

    def new_b():
        return {"n": 0, "arm_ok": 0, "both_ok": 0, "same_choice": 0}

    ov_sum, ov_mean, ov_qa = new_b(), new_b(), new_b()
    by_fam_sum: Dict[str, Dict[str, int]] = {}
    by_dist_sum: Dict[str, Dict[str, int]] = {}
    absent_gaps: List[float] = []
    vecs: Dict[str, List[bool]] = {"overall": [], "qa": []}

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
                qe, qr = scores[base + 2][0], scores[base + 3][0]
                rs_qa.append(qe > qr)
        upd(ov_sum, rs_sum[0], rs_sum[1])
        upd(ov_mean, rs_mean[0], rs_mean[1])
        ok_both = bool(rs_sum[0] and rs_sum[1])
        vecs["overall"].append(ok_both)
        vecs.setdefault(f"fam:{fam}", []).append(ok_both)
        if has_qa:
            upd(ov_qa, rs_qa[0], rs_qa[1])
            vecs["qa"].append(bool(rs_qa[0] and rs_qa[1]))
        bf = by_fam_sum.setdefault(fam, new_b())
        upd(bf, rs_sum[0], rs_sum[1])
        if dist_v:
            dk = f"d{dist_v}"
            bd = by_dist_sum.setdefault(dk, new_b())
            upd(bd, rs_sum[0], rs_sum[1])
            vecs.setdefault(f"dist:{dk}", []).append(ok_both)

    def fmt(b):
        n = max(1, b["n"])
        return {
            "n_pairs": b["n"],
            "arm_mean": round(b["arm_ok"] / (2 * n), 4),
            "both_ok": round(b["both_ok"] / n, 4),
            "ci95": list(wilson_ci95(b["both_ok"], b["n"])),
            "same_choice": round(b["same_choice"] / n, 4),
        }

    return {
        "official_sum": fmt(ov_sum),
        "diag_mean": fmt(ov_mean),
        "diag_qa": fmt(ov_qa),
        "by_family_sum": {k: fmt(v) for k, v in sorted(by_fam_sum.items())},
        "memoria_by_distance_sum": {k: fmt(v) for k, v in sorted(by_dist_sum.items(), key=lambda kv: int(kv[0][1:]))},
        "absent_margin_drop_mean": round(float(np.mean(absent_gaps)), 4) if absent_gaps else 0.0,
    }, vecs


# =============================================================================
# 4. 152M Model Builder + BF16 Inference / KV-Cache Benchmark
# =============================================================================
def build_track_h_model(arch: str, vocab_size: int, device: torch.device, dry_run: bool = False, seed: int = 20270801) -> GlyptonDualBackboneV2:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if dry_run:
        cfg = ModelCfg(
            arch=arch,
            vocab_size=vocab_size,
            width=128,
            ff_dim=320,
            n_layers=4,
            n_heads=4,
            dendron_heads=2,
            global_attn_layers=(1, 3),
            window=128,
            chunk_size=64,
            delays=(1, 2, 4, 8),
            max_seq_len=512,
            dendron_v2=(arch != "transformer"),
            use_triton=(arch == "dendron_h2" and device.type == "cuda"),
            triton_ieee=False,
        )
    else:
        cfg = ModelCfg(
            arch=arch,
            vocab_size=vocab_size,
            width=1024,
            ff_dim=2688,
            n_layers=12,
            n_heads=16,
            dendron_heads=8,
            global_attn_layers=(3, 7, 11),  # 9 DendronM2+SwiGLU + 3 Global RoPE+SwiGLU = 0.25x KV-cache!
            window=128,
            chunk_size=64,
            delays=(1, 2, 4, 8),
            max_seq_len=2048,
            dendron_v2=(arch != "transformer"),
            use_triton=(arch == "dendron_h2" and device.type == "cuda"),
            triton_ieee=False,
        )
    m = GlyptonDualBackboneV2(cfg).to(device)
    scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
    with torch.no_grad():
        for lay in m.layers:
            lay.w_o.weight.mul_(scale)
            lay.w_d.weight.mul_(scale)
    return m


@torch.no_grad()
def bench_150m_cuda_scaling(hyb_m: GlyptonDualBackboneV2, trf_m: GlyptonDualBackboneV2, device: torch.device) -> List[Dict]:
    if device.type != "cuda":
        return []
    hyb_m.eval()
    trf_m.eval()
    rows = []
    # Theoretical analytical BF16 KV-cache per sequence (2 bytes * 2 [K,V] * width * n_kv_layers * L)
    # Plus actual measured forward latency & peak VRAM across L=512..8192
    for L, B in [(512, 4), (1024, 4), (2048, 2), (4096, 1), (8192, 1)]:
        # Ensure RoPE cache covers up to 8192 cleanly
        for mod in (hyb_m, trf_m):
            if mod.rope_cos.shape[0] < L:
                from glypton_dendron_h2.model import build_rope_cache
                c, s = build_rope_cache(L, mod.cfg.width // mod.cfg.n_heads, device)
                mod.rope_cos, mod.rope_sin = c, s
        x = torch.randint(0, hyb_m.cfg.vocab_size, (B, L), device=device)
        res = {"L": L, "B": B}
        for tag, mod in [("dendron_h2_150m", hyb_m), ("transformer_150m", trf_m)]:
            gc.collect()
            torch.cuda.empty_cache()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(2):
                    _ = mod(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(6):
                    _ = mod(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / 6
                vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
            # Exact KV-cache bytes for batch=1 at length L in BF16 (2 bytes * 2 [K,V] * width * kv_layers * L)
            kv_mb = (2 * 2 * mod.cfg.width * mod.kv_cache_layers() * L) / (1024**2)
            # Dendron recurrent state bytes for batch=1 in FP32 (4 bytes * H * dh * dh * dendron_layers)
            dh = mod.cfg.width // mod.cfg.dendron_heads
            state_mb = (4 * mod.cfg.dendron_heads * dh * dh * mod.dendron_layers()) / (1024**2)
            res[tag] = {
                "fwd_ms": round(ms, 2),
                "tok_s": round((B * L) / (ms / 1000.0), 0),
                "peak_vram_mb": round(vram_mb, 1),
                "kv_cache_b1_mb": round(kv_mb, 2),
                "dendron_state_b1_mb": round(state_mb, 2),
                "total_state_b1_mb": round(kv_mb + state_mb, 2),
            }
        rows.append(res)
        print(
            f"  [150M-SCALE L={L:4d} B={B}] Dendron={res['dendron_h2_150m']['fwd_ms']:6.1f}ms ({res['dendron_h2_150m']['tok_s']:7.0f} tok/s, "
            f"state={res['dendron_h2_150m']['total_state_b1_mb']:.1f}MB) | "
            f"Transformer={res['transformer_150m']['fwd_ms']:6.1f}ms ({res['transformer_150m']['tok_s']:7.0f} tok/s, "
            f"KV={res['transformer_150m']['total_state_b1_mb']:.1f}MB)",
            flush=True,
        )
    return rows


# =============================================================================
# 5. Main Track H Orchestrator
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True, help="Directory with bpe_2048.json, val_diagnostico_lm2.json, wiki/relatos/exp/dialogo txts")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "track_h_150m"))
    ap.add_argument("--cache-dir", type=str, default="/tmp/glypton_trackh_cache")
    ap.add_argument("--h1-tokens", type=int, default=190_000_000)
    ap.add_argument("--h2-tokens", type=int, default=60_000_000)
    ap.add_argument("--hf-mb", type=int, default=520, help="Fresh Spanish Wikipedia MB to stream from HF (0 to disable)")
    ap.add_argument("--lr-h1", type=float, default=9.0e-4)
    ap.add_argument("--lr-h2", type=float, default=2.4e-4)
    ap.add_argument("--micro-bs", type=int, default=4, help="Microbatch size at SEQ_LEN=2048 (auto-halves to 2 if OOM)")
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU/GPU smoke test verifying every code path in <20s")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    bpe_path = data_dir / "bpe_2048.json"
    val_mn_path = data_dir / "val_diagnostico_lm2.json"
    conv_path = data_dir / "dialogo_es_conv.txt"
    wiki_tr_path = data_dir / "wiki_train.txt"
    rel_tr_path = data_dir / "relatos_train.txt"
    rel_cf_path = data_dir / "relatos_train_contrafactual.txt"
    wiki_va_path = data_dir / "wiki_val.txt"
    rel_va_path = data_dir / "relatos_val.txt"
    exp_va_path = data_dir / "explicaciones_val.txt"
    exp_tr_path = data_dir / "explicaciones_train.txt"
    for p in (bpe_path, val_mn_path, conv_path, wiki_tr_path, rel_tr_path, rel_cf_path, wiki_va_path, rel_va_path, exp_va_path, exp_tr_path):
        assert p.exists(), f"Missing required dataset file: {p}"

    tok = ByteBpeTokenizer(bpe_path)
    SEQ_LEN = 512 if args.dry_run else 2048

    print(f"=== GLYPTON-DENDRON-H2 TRACK H (150M PAIRED SCALING) | dev={device} | triton={HAS_TRITON} | seq_len={SEQ_LEN} | dry_run={args.dry_run} ===", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} | {props.total_memory/(1024**3):.2f} GB VRAM | PyTorch {torch.__version__}", flush=True)

    # ---- Stage 0: Build / Load Tokenized Dataset Cache ----
    gen_bin = cache_dir / f"gen_es_{SEQ_LEN}.npy"
    conv_t_bin = cache_dir / f"conv_t_{SEQ_LEN}.npy"
    conv_w_bin = cache_dir / f"conv_w_{SEQ_LEN}.npy"
    sents_json = cache_dir / "wiki_sents.json"
    vw_bin, vr_bin, ve_bin = cache_dir / "val_wiki.npy", cache_dir / "val_rel.npy", cache_dir / "val_exp.npy"

    if not gen_bin.exists():
        t0 = time.perf_counter()
        wiki_val_docs = split_raw_docs(wiki_va_path.read_text(encoding="utf-8", errors="replace"))
        rel_val_docs = split_raw_docs(rel_va_path.read_text(encoding="utf-8", errors="replace"))
        exp_val_docs = split_raw_docs(exp_va_path.read_text(encoding="utf-8", errors="replace"))
        val_fps: Set[str] = {d[:140].lower().strip() for d in (wiki_val_docs + rel_val_docs + exp_val_docs)}

        if args.dry_run:
            gen_docs = split_raw_docs(wiki_tr_path.read_text(encoding="utf-8", errors="replace"))[:120]
            conv_docs = split_raw_docs(conv_path.read_text(encoding="utf-8", errors="replace"))[:80]
            wiki_val_docs = wiki_val_docs[:20]
            rel_val_docs = rel_val_docs[:20]
            exp_val_docs = exp_val_docs[:20]
        else:
            gen_docs = (
                split_raw_docs(wiki_tr_path.read_text(encoding="utf-8", errors="replace"))
                + split_raw_docs(rel_tr_path.read_text(encoding="utf-8", errors="replace"))
                + split_raw_docs(rel_cf_path.read_text(encoding="utf-8", errors="replace"))
            )
            extra_conv: List[str] = []
            if args.hf_mb > 0:
                try:
                    try:
                        from datasets import load_dataset
                    except ImportError:
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
                        from datasets import load_dataset
                    ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
                    tot_b, cap_b, seen_r = 0, int(args.hf_mb * 1024 * 1024), 0
                    for row in ds:
                        seen_r += 1
                        if seen_r <= 25_000:
                            continue
                        txt = (row.get("text") or "").strip()
                        title = (row.get("title") or "").strip()
                        if len(txt) < 400 or txt[:140].lower().strip() in val_fps:
                            continue
                        clip = txt[:10000]
                        gen_docs.append(clip)
                        tot_b += len(clip.encode("utf-8", errors="ignore"))
                        if len(extra_conv) < 28_000 and 4 <= len(title) <= 60 and not title[0].isdigit() and not any(c in title for c in "():/"):
                            paras = [p.strip() for p in clip.split("\n\n") if len(p.strip()) >= 110]
                            if paras:
                                extra_conv.append(f"<USER> Explícame brevemente qué es {title}.\n<ASST> {paras[0][:500].strip()}")
                        if tot_b >= cap_b:
                            break
                    print(f"[DATA HF OK] +{tot_b/1e6:.1f} MB fresh Wiki ES | +{len(extra_conv):,} fresh QA", flush=True)
                except Exception as e:
                    print(f"[DATA HF WARN] Stream skipped ({e})", flush=True)
            conv_docs = split_raw_docs(conv_path.read_text(encoding="utf-8", errors="replace")) + extra_conv

        wiki_sents: List[str] = []
        for wd in gen_docs[:50_000]:
            for s in re.split(r"(?<=[.!?])\s+", wd):
                s = s.strip()
                if 48 <= len(s) <= 210 and s[0].isupper() and s.endswith(".") and "==" not in s:
                    wiki_sents.append(s)
                    if len(wiki_sents) >= (2000 if args.dry_run else 100_000):
                        break
            if len(wiki_sents) >= (2000 if args.dry_run else 100_000):
                break
        sents_json.write_text(json.dumps(wiki_sents, ensure_ascii=False), encoding="utf-8")

        random.Random(20270801).shuffle(gen_docs)
        n_w = 1 if args.dry_run else min(8, max(2, (os.cpu_count() or 4) // 2))
        gen_toks = parallel_tokenize_flat(gen_docs, bpe_path, n_workers=n_w)
        np.save(gen_bin, gen_toks)
        random.Random(20270801).shuffle(conv_docs)
        ct, cw = pack_conv_docs(conv_docs, tok, SEQ_LEN, ans_weight=3.0)
        np.save(conv_t_bin, ct)
        np.save(conv_w_bin, cw)
        np.save(vw_bin, parallel_tokenize_flat(wiki_val_docs, bpe_path, n_workers=1))
        np.save(vr_bin, parallel_tokenize_flat(rel_val_docs, bpe_path, n_workers=1))
        np.save(ve_bin, parallel_tokenize_flat(exp_val_docs, bpe_path, n_workers=1))
        print(f"[DATA OK] {time.perf_counter()-t0:.1f}s | gen={len(gen_toks)/1e6:.2f}M tok | sents={len(wiki_sents):,} | conv_blocks={ct.shape[0]:,}", flush=True)

    gen_arr = np.load(gen_bin, mmap_mode="r")
    conv_t, conv_w = np.load(conv_t_bin, mmap_mode="r"), np.load(conv_w_bin, mmap_mode="r")
    val_wiki, val_rel, val_exp = np.load(vw_bin), np.load(vr_bin), np.load(ve_bin)
    wiki_sents = json.loads(sents_json.read_text(encoding="utf-8"))

    # ---- Programmatic Zero-Leakage Audit ----
    eval_stream = InfinitePairedSpanishStreamV3(tok, wiki_sents, val_mn_path, seed=999999)
    audit_names = {eval_stream.fresh_name().lower() for _ in range(2000)}
    audit_codes = {eval_stream.fresh_code().lower() for _ in range(1000)}
    assert len(audit_names & eval_stream.val_ents) == 0, "Entity leak detected!"
    assert len(audit_codes & eval_stream.val_ents) == 0, "Code leak detected!"
    print(f"[ZERO-LEAK AUDIT OK] 3,000 fresh names/codes vs {len(eval_stream.val_ents)} val tokens -> 0 overlap!", flush=True)

    # Fixed held-out own-format probe & native 2048-ctx distance probes (d16, d256, d1024, d1800)
    n_own = 10 if args.dry_run else 200
    n_dist_each = 4 if args.dry_run else 50
    heldout_own = [eval_stream.sample_pair_prompt_answer(kind=(i % 5), max_tokens_budget=SEQ_LEN - 64) for i in range(n_own)]
    dist_targets = [("d16", 0), ("d256", 240)] if args.dry_run else [("d16", 0), ("d256", 240), ("d1024", 980), ("d1800", 1740)]
    heldout_dist: Dict[str, List[Tuple[Tuple[str, str], Tuple[str, str]]]] = {
        k: [eval_stream.sample_distance_pair(ft) for _ in range(n_dist_each)] for k, ft in dist_targets
    }

    def eval_heldout_dist(model: nn.Module, ablate_memory: bool = False, ablate_global_attn: bool = False) -> Tuple[Dict, Dict[str, List[bool]]]:
        summary, vecs = {}, {}
        for dk, plist in heldout_dist.items():
            s, v = eval_pair_list(model, plist, tok, device, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
            summary[dk] = s
            vecs[dk] = v
        return summary, vecs

    # ---- Training Function (Pure BF16, Auto-VRAM micro-bs, Auto-Resume, Rollback Guard) ----
    def train_arm(name: str, arch: str) -> Tuple[GlyptonDualBackboneV2, Dict, Dict[str, List[bool]], Dict[str, List[bool]]]:
        ckpt_path = out_dir / f"glypton_trackh_{name}.pt"
        summary_path = out_dir / f"summary_trackh_{name}.json"
        model = build_track_h_model(arch, tok.vocab_size, device, dry_run=args.dry_run, seed=20270801)
        opt = MuonHybridOpt(model, lr=args.lr_h1, wd=0.02)

        # Target global step = 32,768 tokens (dry_run: 2,048 tokens)
        if args.dry_run:
            micro_bs, grad_accum = 2, 2
            h1_steps, h2_steps = 6, 4
            eval_steps = {6, 10}
            warmup_h1, warmup_h2 = 2, 1
        else:
            # Auto-probe micro_bs=4 at SEQ_LEN=2048 on 24GB RTX 4090; cleanly fall back to 2 if tight
            micro_bs = int(args.micro_bs)
            if device.type == "cuda" and micro_bs >= 4:
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    tx = torch.randint(0, tok.vocab_size, (micro_bs, SEQ_LEN), device=device)
                    ty = torch.randint(0, tok.vocab_size, (micro_bs, SEQ_LEN), device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        tloss = F.cross_entropy(model(tx).reshape(-1, tok.vocab_size), ty.reshape(-1))
                    tloss.backward()
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    model.zero_grad(set_to_none=True)
                    del tx, ty, tloss
                    torch.cuda.empty_cache()
                    if peak_gb > 20.5:
                        print(f"  [PREFLIGHT] micro_bs={micro_bs} peak={peak_gb:.2f}GB -> switching safely to micro_bs=2", flush=True)
                        micro_bs = 2
                    else:
                        print(f"  [PREFLIGHT] micro_bs={micro_bs} OK (peak={peak_gb:.2f}GB / 23.5GB)", flush=True)
                except torch.cuda.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"  [PREFLIGHT] micro_bs={micro_bs} OOM -> switching cleanly to micro_bs=2", flush=True)
                    micro_bs = 2
            grad_accum = max(1, 32_768 // (micro_bs * SEQ_LEN))
            toks_per_step = micro_bs * grad_accum * SEQ_LEN
            h1_steps = max(1, args.h1_tokens // toks_per_step)
            h2_steps = max(1, args.h2_tokens // toks_per_step)
            warmup_h1, warmup_h2 = 200, 60
            h2_pol = h1_steps + int(h2_steps * 0.80)
            eval_steps = {h1_steps // 2, h1_steps, h1_steps + h2_steps // 2, h2_pol, h1_steps + h2_steps}

        toks_per_step = micro_bs * grad_accum * SEQ_LEN
        total_steps = h1_steps + h2_steps
        h2_polish_start = h1_steps + int(h2_steps * 0.80)

        start_step = 0
        curve: List[Dict] = []
        elapsed_prior = 0.0
        rollbacks = 0
        lr_scale = 1.0

        # Auto-resume if a partial/complete checkpoint already exists on disk!
        if ckpt_path.exists() and not args.dry_run:
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict({k: v.to(device) for k, v in saved["state_dict"].items()}, strict=True)
            start_step = int(saved.get("step", 0))
            curve = list(saved.get("curve", []))
            elapsed_prior = float(saved.get("elapsed_sec", 0.0))
            print(f"[RESUME] Loaded {ckpt_path.name} at step {start_step}/{total_steps} ({elapsed_prior:.1f}s elapsed)", flush=True)

        print(
            f"\n=== TRACK H [{name}] | arch={arch} | params={model.param_count():,} | "
            f"dendron={model.dendron_layers()} kv={model.kv_cache_layers()} | "
            f"H1={h1_steps} ({h1_steps*toks_per_step/1e6:.1f}M) + H2={h2_steps} ({h2_steps*toks_per_step/1e6:.1f}M) | "
            f"bs={micro_bs}x{grad_accum}x{SEQ_LEN}={toks_per_step:,} tok/step ===",
            flush=True,
        )

        rng = np.random.default_rng(20270801 + start_step)
        train_stream = InfinitePairedSpanishStreamV3(tok, wiki_sents, val_mn_path, seed=20270801 + start_step * 17)
        n_gen, n_conv = len(gen_arr) - SEQ_LEN - 1, len(conv_t)
        use_bf16 = device.type == "cuda"

        # Keep lightweight BF16 backup on CPU for instant spike rollback
        last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}
        t0 = time.perf_counter()

        def sample_microbatch(in_h1: bool, in_polish: bool, ga: int) -> Tuple[np.ndarray, np.ndarray]:
            """Build (micro_bs, SEQ_LEN+1) tokens and (micro_bs, SEQ_LEN) target weights cleanly for micro_bs=2 or 4."""
            if in_h1:
                # 87.5% clean Spanish + 12.5% chat (achieved cleanly across grad_accum steps)
                n_chat = 1 if (ga % (4 if micro_bs == 2 else 2) == 0) else 0
                n_es = micro_bs - n_chat
                g_starts = rng.integers(0, n_gen, size=n_es)
                g_seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64)
                g_wts = np.ones((n_es, SEQ_LEN), dtype=np.float32)
                if n_chat > 0:
                    d_idx = rng.integers(0, n_conv, size=n_chat)
                    return np.concatenate([g_seqs, conv_t[d_idx].astype(np.int64)], axis=0), np.concatenate([g_wts, conv_w[d_idx, 1:].astype(np.float32)], axis=0)
                return g_seqs, g_wts
            elif not in_polish:
                # 25% counterfactual mirror pairs (1 pair = 2 seqs every 8 seqs), 62.5% clean ES, 12.5% chat
                use_pair = (ga % 2 == 0) if micro_bs == 4 else (ga % 4 == 0)
                use_chat = (ga % 2 == 1) if micro_bs == 4 else (ga % 4 == 2)
                parts_t, parts_w = [], []
                rem = micro_bs
                if use_pair and rem >= 2:
                    ps, pw = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=4.0)
                    parts_t.append(ps)
                    parts_w.append(pw[:, 1:])
                    rem -= 2
                if use_chat and rem >= 1:
                    d_idx = rng.integers(0, n_conv, size=1)
                    parts_t.append(conv_t[d_idx].astype(np.int64))
                    parts_w.append(conv_w[d_idx, 1:].astype(np.float32))
                    rem -= 1
                if rem > 0:
                    g_starts = rng.integers(0, n_gen, size=rem)
                    parts_t.append(np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64))
                    parts_w.append(np.ones((rem, SEQ_LEN), dtype=np.float32))
                return np.concatenate(parts_t, axis=0), np.concatenate(parts_w, axis=0)
            else:
                # Polish: 12.5% mirrors, 75% clean ES, 12.5% chat
                use_pair = (ga == 0)
                use_chat = (ga % 2 == 1) if micro_bs == 4 else (ga % 4 == 2)
                parts_t, parts_w = [], []
                rem = micro_bs
                if use_pair and rem >= 2:
                    ps, pw = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=3.0)
                    parts_t.append(ps)
                    parts_w.append(pw[:, 1:])
                    rem -= 2
                if use_chat and rem >= 1:
                    d_idx = rng.integers(0, n_conv, size=1)
                    parts_t.append(conv_t[d_idx].astype(np.int64))
                    parts_w.append(conv_w[d_idx, 1:].astype(np.float32))
                    rem -= 1
                if rem > 0:
                    g_starts = rng.integers(0, n_gen, size=rem)
                    parts_t.append(np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in g_starts]).astype(np.int64))
                    parts_w.append(np.ones((rem, SEQ_LEN), dtype=np.float32))
                return np.concatenate(parts_t, axis=0), np.concatenate(parts_w, axis=0)

        for step in range(start_step + 1, total_steps + 1):
            in_h1 = step <= h1_steps
            in_polish = step > h2_polish_start
            model.train()
            opt.zero_grad()

            if in_h1:
                base_lr = (
                    args.lr_h1 * (step / max(1, warmup_h1))
                    if step <= warmup_h1
                    else (2.0e-4 + 0.5 * (args.lr_h1 - 2.0e-4) * (1.0 + math.cos(math.pi * (step - warmup_h1) / max(1, h1_steps - warmup_h1))))
                )
            else:
                s2 = step - h1_steps
                base_lr = (
                    2.0e-4 + (args.lr_h2 - 2.0e-4) * (s2 / max(1, warmup_h2))
                    if s2 <= warmup_h2
                    else (2.0e-5 + 0.5 * (args.lr_h2 - 2.0e-5) * (1.0 + math.cos(math.pi * (s2 - warmup_h2) / max(1, h2_steps - warmup_h2))))
                )
            cur_lr = base_lr * lr_scale
            opt.set_lr(cur_lr)

            acc_loss = 0.0
            for ga in range(grad_accum):
                batch, w_batch = sample_microbatch(in_h1, in_polish, ga)
                x_t = torch.from_numpy(batch[:, :-1]).to(device, non_blocking=True)
                y_t = torch.from_numpy(batch[:, 1:]).to(device, non_blocking=True)
                w_t = torch.from_numpy(w_batch).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg = model(x_t)
                    ce = F.cross_entropy(lg.float().reshape(-1, model.cfg.vocab_size), y_t.reshape(-1), reduction="none").view_as(w_t)
                    ce_loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
                    sp_reg = 2e-4 * model.long_write_sparsity_loss() if arch != "transformer" else 0.0
                    loss = (ce_loss + sp_reg) / grad_accum
                loss.backward()
                acc_loss += float(ce_loss.detach().item()) / grad_accum

            if (not math.isfinite(acc_loss)) or acc_loss > 14.0:
                opt.zero_grad()
                model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in last_good_sd.items()}, strict=True)
                opt.reset_buffers()
                lr_scale = max(0.30, lr_scale * 0.65)
                rollbacks += 1
                print(f"  [GUARD step {step}] Spike/NaN ({acc_loss:.2f}) -> rolled back! lr_scale={lr_scale:.2f} (total={rollbacks})", flush=True)
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            stepped = opt.step(scaler=None, ddp_active=False)
            if not stepped:
                opt.zero_grad()
                rollbacks += 1
                print(f"  [GUARD step {step}] Non-finite grad skipped (total={rollbacks})", flush=True)
                continue

            if step % 200 == 0:
                last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}

            if step == 1 or step % (2 if args.dry_run else 200) == 0 or step in eval_steps:
                dt = elapsed_prior + (time.perf_counter() - t0)
                done_tok = step * toks_per_step
                tag = "H1-ES  " if in_h1 else ("H2-POL " if in_polish else "H2-MID ")
                print(f"  [{tag}] step {step:4d}/{total_steps} | tok={done_tok/1e6:6.2f}M | {dt:7.1f}s ({done_tok/max(1e-6,dt):7.0f} tok/s) | wloss={acc_loss:.4f} | lr={cur_lr:.2e}", flush=True)

            if step in eval_steps:
                t_ev = time.perf_counter()
                wb = eval_bpb(model, val_wiki, tok, device, seq_len=SEQ_LEN, max_tokens=(16_384 if args.dry_run else 262_144))
                rb = eval_bpb(model, val_rel, tok, device, seq_len=SEQ_LEN, max_tokens=(16_384 if args.dry_run else 262_144))
                eb = eval_bpb(model, val_exp, tok, device, seq_len=min(512, SEQ_LEN), max_tokens=(8_192 if args.dry_run else 131_072))
                own, _ = eval_pair_list(model, heldout_own, tok, device)
                hdist, _ = eval_heldout_dist(model)
                mn, _ = eval_mara_nilo_full(model, val_mn_path, tok, device, max_pairs=(24 if args.dry_run else None))
                md = mn["memoria_by_distance_sum"]
                bf = mn["by_family_sum"]
                pt = {
                    "step": step,
                    "stage": "H1_clean_es" if in_h1 else ("H2_polish" if in_polish else "H2_midtrain"),
                    "tokens": step * toks_per_step,
                    "wiki_val_bpb": round(wb, 4),
                    "relatos_val_bpb": round(rb, 4),
                    "exp_val_bpb": round(eb, 4),
                    "heldout_own": own,
                    "heldout_dist_2048": hdist,
                    "mara_nilo": mn,
                }
                curve.append(pt)
                d1800_s = f" d1800={hdist['d1800']['both_ok']*100:.0f}%" if "d1800" in hdist else ""
                print(
                    f"  >>> [VAL step {step} ({time.perf_counter()-t_ev:.1f}s)] wiki={wb:.4f} rel={rb:.4f} exp={eb:.4f} | "
                    f"OWN={own['both_ok']*100:.1f}% | MN_sum={mn['official_sum']['both_ok']*100:.1f}% (arm={mn['official_sum']['arm_mean']*100:.1f}%) "
                    f"MN_qa={mn['diag_qa']['both_ok']*100:.1f}% | "
                    f"roles={bf.get('identidad_y_roles',{}).get('both_ok',0)*100:.0f}% "
                    f"upd={bf.get('actualizacion_estado',{}).get('both_ok',0)*100:.0f}% "
                    f"icl={bf.get('aprendizaje_en_contexto',{}).get('both_ok',0)*100:.0f}% "
                    f"neg={bf.get('composicion_y_negacion',{}).get('both_ok',0)*100:.0f}% | "
                    f"d16={md.get('d16',{}).get('both_ok',0)*100:.0f}% d64={md.get('d64',{}).get('both_ok',0)*100:.0f}% "
                    f"d256={md.get('d256',{}).get('both_ok',0)*100:.0f}% d1024={md.get('d1024',{}).get('both_ok',0)*100:.0f}%{d1800_s} | "
                    f"abs_drop={mn['absent_margin_drop_mean']:+.2f}",
                    flush=True,
                )
                # Save compact BF16 checkpoint for safe resume & final release (~305 MB)
                torch.save(
                    {
                        "cfg": asdict(model.cfg),
                        "step": step,
                        "elapsed_sec": round(elapsed_prior + (time.perf_counter() - t0), 1),
                        "curve": curve,
                        "state_dict": {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()},
                    },
                    ckpt_path,
                )

        elapsed = elapsed_prior + (time.perf_counter() - t0)
        final_mn, final_mn_vecs = eval_mara_nilo_full(model, val_mn_path, tok, device, max_pairs=(24 if args.dry_run else None))
        final_dist, final_dist_vecs = eval_heldout_dist(model)

        gates_tel, abl_dend_mn, abl_dend_dist, abl_dend_wiki = None, None, None, None
        abl_attn_mn, abl_attn_dist, abl_attn_wiki = None, None, None
        if arch != "transformer":
            gates_tel = model.gate_telemetry()
            abl_dend_mn, _ = eval_mara_nilo_full(model, val_mn_path, tok, device, max_pairs=(24 if args.dry_run else None), ablate_memory=True)
            abl_dend_dist, _ = eval_heldout_dist(model, ablate_memory=True)
            abl_dend_wiki = round(eval_bpb(model, val_wiki, tok, device, seq_len=SEQ_LEN, max_tokens=(16_384 if args.dry_run else 131_072), ablate_memory=True), 4)
            print(f"  >>> [ABLACION #1 --ablate-dendron (9/12 muted)] wiki={abl_dend_wiki} | MN_sum={abl_dend_mn['official_sum']['both_ok']*100:.1f}% | dist2048={ {k:v['both_ok'] for k,v in abl_dend_dist.items()} }", flush=True)

            abl_attn_mn, _ = eval_mara_nilo_full(model, val_mn_path, tok, device, max_pairs=(24 if args.dry_run else None), ablate_global_attn=True)
            abl_attn_dist, _ = eval_heldout_dist(model, ablate_global_attn=True)
            abl_attn_wiki = round(eval_bpb(model, val_wiki, tok, device, seq_len=SEQ_LEN, max_tokens=(16_384 if args.dry_run else 131_072), ablate_global_attn=True), 4)
            print(f"  >>> [ABLACION #2 --ablate-global-attn (3/12 muted -> 0 attn!)] wiki={abl_attn_wiki} | MN_sum={abl_attn_mn['official_sum']['both_ok']*100:.1f}% | dist2048={ {k:v['both_ok'] for k,v in abl_attn_dist.items()} }", flush=True)

        summary = {
            "arch": model.cfg.arch,
            "width": model.cfg.width,
            "ff_dim": model.cfg.ff_dim,
            "n_layers": model.cfg.n_layers,
            "dendron_layers": model.dendron_layers(),
            "kv_cache_layers": model.kv_cache_layers(),
            "params": model.param_count(),
            "seq_len": SEQ_LEN,
            "tokens": total_steps * toks_per_step,
            "elapsed_sec": round(elapsed, 1),
            "avg_tok_s": round((total_steps * toks_per_step) / max(1e-3, elapsed), 0),
            "rollbacks": rollbacks,
            "gate_telemetry": gates_tel,
            "final_mara_nilo": final_mn,
            "final_heldout_dist_2048": final_dist,
            "ablated_dendron_mara_nilo": abl_dend_mn,
            "ablated_dendron_dist_2048": abl_dend_dist,
            "ablated_dendron_wiki_bpb": abl_dend_wiki,
            "ablated_global_attn_mara_nilo": abl_attn_mn,
            "ablated_global_attn_dist_2048": abl_attn_dist,
            "ablated_global_attn_wiki_bpb": abl_attn_wiki,
            "curve": curve,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return model, summary, final_mn_vecs, final_dist_vecs

    # ---- Run Paired Arms Sequentially (frees full VRAM between arms!) ----
    hyb_m, hyb_sum, hyb_mn_vecs, hyb_dist_vecs = train_arm("dendron_h2_150m", "dendron_h2")
    hyb_m.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    trf_m, trf_sum, trf_mn_vecs, trf_dist_vecs = train_arm("transformer_150m", "transformer")

    # ---- Exact Paired McNemar Significance (Dendron-H2-150M vs Transformer-150M) ----
    mcnemar_mn = {k: exact_mcnemar(hyb_mn_vecs[k], trf_mn_vecs[k]) for k in hyb_mn_vecs if k in trf_mn_vecs and len(hyb_mn_vecs[k]) == len(trf_mn_vecs[k])}
    mcnemar_dist = {k: exact_mcnemar(hyb_dist_vecs[k], trf_dist_vecs[k]) for k in hyb_dist_vecs if k in trf_dist_vecs}
    print(f"\n=== EXACT PAIRED McNEMAR (Dendron-H2-150M vs Transformer-150M) ===", flush=True)
    print(f"  Overall MN_sum: {json.dumps(mcnemar_mn.get('overall', {}))}", flush=True)
    for dk in mcnemar_dist:
        print(f"  Heldout {dk:5s}: {json.dumps(mcnemar_dist[dk])}", flush=True)

    # ---- Move Hybrid back to GPU for Phase-2 (V2 vs V3), CUDA Scaling & Generations ----
    hyb_m.to(device).eval()
    trf_m.eval()

    print("\n=== REAL 152M BF16 CUDA THROUGHPUT & KV-CACHE SCALING ===", flush=True)
    cuda_scaling = [] if args.dry_run else bench_150m_cuda_scaling(hyb_m, trf_m, device)

    # ---- Phase-2 0-BP Continual Learning: Phase2BankV2 vs Phase2BankV3 Side-by-Side ----
    rng_d = random.Random(6502)
    d0_tr = [tok.encode_doc(d) for d in split_raw_docs(exp_tr_path.read_text(encoding="utf-8", errors="replace"))]
    d0_va = [tok.encode_doc(d) for d in split_raw_docs(exp_va_path.read_text(encoding="utf-8", errors="replace"))]
    d1 = [f"Bitacora aeroespacial: el {['modulo Kestrel','sonda Altair','cohete Boreal','transbordador Vesper','satelite Draco','estacion Zenith'][i%6]} opera en orbita {['heliosincrona','geoestacionaria','lunar-polar','cislunar','transferencia-hohmann','baja-ecuatorial'][(i*3+1)%6]} a {410+(i*31)%620} km con {['metano criogenico','hidrazina catalitica','propulsion ionica de xenon','oxigeno liquido subenfriado','plasma magnetico'][(i*5+2)%5]}." for i in range(96)]
    d2 = [f"Informe clinico protocolizado: ante sospecha de {['insuficiencia diastolica','nefropatia glomerular','arritmia auricular paroxistica','hipertension pulmonar','miocarditis viral','estenosis aortica'][i%6]}, medir {['troponina ultrasensible','peptido natriuretico','cistatina serica','creatinina plasmatica','proteina C reactiva','lactato arterial'][(i*3+2)%6]} y confirmar mediante {['ecocardiograma Doppler','resonancia cardiaca con gadolinio','biopsia renal dirigida','electrocardiograma ambulatorio','prueba de esfuerzo cardiopulmonar'][(i*5+1)%5]}." for i in range(96)]
    d3 = [f"Memoria operativa interna: el {['proyecto Orion','proyecto Bruma','proyecto Faro-Norte','proyecto Solsticio','proyecto Calima','proyecto Prisma'][i%6]} pertenece a la division de {['energia fotovoltaica','logistica maritima','microfinanzas cooperativas','agricultura de precision','biotecnologia industrial'][(i*7+3)%5]} bajo la responsabilidad de {['directora Elena','arquitecto Tomas','analista Sofia','coordinador Mateo','ingeniera Clara','auditor Diego'][(i*3+1)%6]}." for i in range(96)]
    for lst in (d1, d2, d3):
        rng_d.shuffle(lst)

    n_ev_d = 8 if args.dry_run else 40
    vw_docs = [tok.encode_doc(d) for d in split_raw_docs(wiki_va_path.read_text(encoding="utf-8", errors="replace"))[:n_ev_d]]
    vr_docs = [tok.encode_doc(d) for d in split_raw_docs(rel_va_path.read_text(encoding="utf-8", errors="replace"))[:n_ev_d]]
    eval_6 = [
        ("wiki_val", vw_docs),
        ("relatos_val", vr_docs),
        ("D0_exp", d0_va[:n_ev_d]),
        ("D1_aero", [tok.encode_doc(x) for x in d1[64 : 64 + n_ev_d]]),
        ("D2_clinico", [tok.encode_doc(x) for x in d2[64 : 64 + n_ev_d]]),
        ("D3_corp", [tok.encode_doc(x) for x in d3[64 : 64 + n_ev_d]]),
    ]

    empty_b = Phase2BankV3(hyb_m.cfg.width, hyb_m.cfg.vocab_size, device)
    sc_init = {k: round(empty_b.eval_docs_bpb(hyb_m, d, tok), 4) for k, d in eval_6}
    print(f"\n[Fase-2 · Base 150M Congelada] {sc_init}", flush=True)

    p2_results = {}
    bank_v3_final = None
    for blabel, bcls in [("Phase2BankV2", Phase2BankV2), ("Phase2BankV3", Phase2BankV3)]:
        bank = bcls(hyb_m.cfg.width, hyb_m.cfg.vocab_size, device)
        bank.calibrate(hyb_m, gen_arr, max_toks=(4096 if args.dry_run else 24_576))
        steps_out = []
        p_max = 3000 if args.dry_run else 20_000
        for dname, dtr, ps in [
            ("D0_exp", d0_tr[: (12 if args.dry_run else len(d0_tr))], 2),
            ("D1_aero", [tok.encode_doc(x) for x in d1[: (16 if args.dry_run else 64)]], 4),
            ("D2_clinico", [tok.encode_doc(x) for x in d2[: (16 if args.dry_run else 64)]], 4),
            ("D3_corp", [tok.encode_doc(x) for x in d3[: (16 if args.dry_run else 64)]], 4),
        ]:
            r = bank.learn_docs(hyb_m, dtr, passes=ps, max_tokens=p_max)
            sc = {k: round(bank.eval_docs_bpb(hyb_m, d, tok), 4) for k, d in eval_6}
            steps_out.append({"domain": dname, "meta": r, "scores": sc})
            print(f"[{blabel} 0-BP -> {dname:10s}] comps={r['total_comps']:2d} (+{r['sprouts']}) | {sc}", flush=True)

        # Measure open-domain false latches on wiki_val + relatos_val
        false_latches, total_open_toks = 0, 0
        for seq in (vw_docs + vr_docs):
            s_c = seq[:256]
            if len(s_c) < 6:
                continue
            with torch.no_grad():
                bl = hyb_m(torch.tensor(s_c[:-1], dtype=torch.long, device=device).unsqueeze(0))[0].float()
            cl = bank.forward_combined(hyb_m, s_c[:-1])
            if hasattr(bank, "last_telemetry"):
                false_latches += int(bank.last_telemetry["latched_tokens"])
            else:
                false_latches += int(((cl - bl).abs().max(dim=-1).values > 1e-6).sum().item())
            total_open_toks += len(s_c) - 1

        p2_results[blabel] = {
            "steps": steps_out,
            "wiki_drift_bpb": round(steps_out[-1]["scores"]["wiki_val"] - sc_init["wiki_val"], 5),
            "relatos_drift_bpb": round(steps_out[-1]["scores"]["relatos_val"] - sc_init["relatos_val"], 5),
            "open_false_latched_tokens": false_latches,
            "open_total_tokens": total_open_toks,
            "open_false_latch_rate_pct": round(100.0 * false_latches / max(1, total_open_toks), 4),
        }
        print(f"  >>> [{blabel} OPEN-DOMAIN AUDIT] wiki_drift={p2_results[blabel]['wiki_drift_bpb']:+.5f} | rel_drift={p2_results[blabel]['relatos_drift_bpb']:+.5f} | false_latches={false_latches}/{total_open_toks} ({p2_results[blabel]['open_false_latch_rate_pct']:.3f}%)", flush=True)
        if blabel == "Phase2BankV3":
            bank_v3_final = bank

    # ---- Raw Spanish & Conversational Generations ----
    prompts = [
        "La termodinámica es la rama de la física que",
        "Bitacora aeroespacial: el modulo Kestrel opera en orbita",
        "Informe clinico protocolizado: ante sospecha de insuficiencia diastolica, medir",
        "Memoria operativa interna: el proyecto Orion pertenece a la division de",
        "<USER> Hola, ¿qué puedes hacer?\n<ASST>",
        "<USER> Explícame brevemente qué es la termodinámica.\n<ASST>",
        "Uluna pasó la maleta a Crovel. Acto seguido, Falon ofreció una jarra a Uluna. Quien obtuvo la maleta al momento fue",
        "Harlon pasó la jarra a Varlon. Enseguida, Varlon depositó la jarra en el balcón angosto. Luego, Brisena no movió ninguna pieza de el balcón angosto hacia la despensa fresca. En definitiva, la jarra permanece ahora en",
        "Clave local: tramik designa acero; plomax designa plomo; drevik designa llama. Caso verificado: plomax designa plomo. Con esta clave, tramik designa",
    ]
    gens = []
    print("\n=== GENERACIONES CRUDAS EN ESPAÑOL (150M) ===", flush=True)
    for pr in prompts[: (3 if args.dry_run else len(prompts))]:
        g1 = empty_b.generate(hyb_m, tok, pr, max_new=(20 if args.dry_run else 56), temp=0.35, rep_pen=1.18, seed=42)
        g2 = bank_v3_final.generate(hyb_m, tok, pr, max_new=(20 if args.dry_run else 56), temp=0.35, rep_pen=1.18, seed=42)
        g3 = empty_b.generate(trf_m, tok, pr, max_new=(20 if args.dry_run else 56), temp=0.35, rep_pen=1.18, seed=42)
        gens.append({"prompt": pr, "dendron_150m_f1": g1, "dendron_150m_f2_v3": g2, "transformer_150m": g3})
        print(f"\nPrompt: {pr}\n  Dendron F1   : {g1}\n  Dendron F2-V3: {g2}\n  Transformer  : {g3}", flush=True)

    # ---- Pre-registered Track H Go/No-Go Verifier (H1..H8) ----
    h_final = hyb_sum["final_mara_nilo"]
    h_abl_d = hyb_sum["ablated_dendron_mara_nilo"]
    h_wiki_final = hyb_sum["curve"][-1]["wiki_val_bpb"]
    t_wiki_final = trf_sum["curve"][-1]["wiki_val_bpb"]
    kv_ratio = round(hyb_sum["kv_cache_layers"] / max(1, trf_sum["kv_cache_layers"]), 4)
    p2v3 = p2_results["Phase2BankV3"]
    go_nogo = {
        "H1_wiki_bpb_beats_25m_122": h_wiki_final < 1.22,
        "H2_d256_ge_75": h_final["memoria_by_distance_sum"].get("d256", {}).get("both_ok", 0.0) >= 0.75,
        "H3_d1024_ge_65": h_final["memoria_by_distance_sum"].get("d1024", {}).get("both_ok", 0.0) >= 0.65,
        "H4_d1800_ge_55": hyb_sum["final_heldout_dist_2048"].get("d1800", {}).get("both_ok", 0.0) >= 0.55,
        "H5_negation_ge_70": h_final["by_family_sum"].get("composicion_y_negacion", {}).get("both_ok", 0.0) >= 0.70,
        "H6_dendron_causal_ablation": (
            (h_final["official_sum"]["both_ok"] - h_abl_d["official_sum"]["both_ok"]) >= 0.25
            and (hyb_sum["ablated_dendron_wiki_bpb"] - h_wiki_final) >= 0.15
        ),
        "H7_phase2v3_zero_drift_and_immut": (
            p2v3["wiki_drift_bpb"] <= 0.002
            and p2v3["open_false_latch_rate_pct"] <= 1.0
            and all(st["meta"]["base_immutable"] for st in p2v3["steps"])
        ),
        "H8_kv_cache_4x_smaller": kv_ratio <= 0.25,
    }
    go_nogo["ALL_GATES_PASS"] = all(go_nogo.values())
    print(f"\n=== VEREDICTO PRE-REGISTRADO TRACK H (H1..H8) ===\n{json.dumps(go_nogo, indent=2)}", flush=True)

    # Save Dual Checkpoint (Phase-1 BF16 + Phase2BankV3)
    torch.save(
        {
            "cfg": asdict(hyb_m.cfg),
            "phase1_trackh_state_dict": {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in hyb_m.state_dict().items()},
            "phase2_v3_comps": [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in c.items()} for c in bank_v3_final.comps],
            "mu_h": bank_v3_final.mu_h.cpu(),
            "mu_e": bank_v3_final.mu_e.cpu(),
            "sig_h": bank_v3_final.sig_h,
            "sig_e": bank_v3_final.sig_e,
        },
        out_dir / "glypton_dendron_h2_150m_trackh_dual_v3.pt",
    )

    report = {
        "track": "Track H — Glypton-Dendron-H2-150M (9 DendronM2+SwiGLU Triton-TF32 + 3 Global RoPE, 0.25x KV-cache) vs Transformer-150M — Paired From-Scratch 250M Tokens @ 2048-ctx",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dry_run": args.dry_run,
        "kv_cache_ratio_vs_transformer": kv_ratio,
        "wiki_val_bpb_delta_dendron_minus_transformer": round(h_wiki_final - t_wiki_final, 4),
        "go_nogo_preregistered": go_nogo,
        "mcnemar_val_diagnostico": mcnemar_mn,
        "mcnemar_heldout_dist_2048": mcnemar_dist,
        "cuda_150m_scaling": cuda_scaling,
        "dendron_h2_150m": hyb_sum,
        "transformer_150m": trf_sum,
        "phase2_init_bpb": sc_init,
        "phase2_v2_vs_v3": p2_results,
        "generations": gens,
    }
    res_path = out_dir / "resultados_track_h_150m.json"
    res_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Complete Track H 150M ledger saved -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
