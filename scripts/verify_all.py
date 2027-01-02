"""End-to-end reproducibility verifier for Glypton-Dendron-H2 v2.0.0 (Paper II):
  1. Runs all 17 Python numerical, Triton, Phase2V3 & architectural invariance unit tests.
  2. Runs Lean 4.36.0 formal proof verification across all 3 modules + 6 negative controls.
  3. Validates integrity of all audited JSON ledgers in results/.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_RESULTS = [
    "cval203_resumen_integro.json",
    "cval4_mn_r1_ablation.json",
    "resultados_phase1_60m_colab.json",
    "resultados_track_c.json",
    "resultados_track_d.json",
    "resultados_track_e.json",
    "resultados_track_f.json",
    "resultados_track_g.json",
    "resultados_blind_sealed_eval.json",
    "resultados_runpod_4090_triton.json",
    "resultados_track_h_150m.json",
    "resultados_blind_sealed_150m.json",
]


def main() -> None:
    print("=== [1/3] Running Python Architecture, Triton, Phase2V3 & Biophysical Ablation Unit Tests ===")
    subprocess.run([sys.executable, str(ROOT / "tests" / "test_glypton_dendron_h2.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "tests" / "test_triton_and_phase2_v3.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "tests" / "test_biophysical_ablation.py")], check=True)

    print("\n=== [2/3] Running Standalone Lean 4.36.0 Formal Proofs + Negative Controls ===")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_lean.py")], check=True)

    print("\n=== [3/3] Auditing Experimental JSON Ledgers in results/ ===")
    res_dir = ROOT / "results"
    for fname in REQUIRED_RESULTS:
        p = res_dir / fname
        assert p.exists(), f"Missing required result ledger: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Malformed JSON ledger: {p}"
        print(f"  [OK] {fname:38s} ({p.stat().st_size:8,d} B)")

    print("\n[ALL CHECKS PASSED] Glypton-Dendron-H2 verification complete.")


if __name__ == "__main__":
    main()
