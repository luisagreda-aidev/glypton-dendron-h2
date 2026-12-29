"""Machine-check all 3 standalone Lean 4.36.0 proof modules + 6 falsified negative controls
in glypton-dendron-h2/lean/ and emit clean reproducible verification logs."""
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
LEAN_BIN = Path(r"C:\Users\luisa\.elan\bin\lean.exe")
if not LEAN_BIN.exists():
    LEAN_BIN = Path("lean")

MODULES = [
    ("DeltaNetHouseholder.lean", "lean_verificado_deltanet_householder.txt", "DeltaNetHouseholder"),
    ("HybridKVCacheScaling.lean", "lean_verificado_hybrid_kv_scaling.txt", "HybridKVCacheScaling"),
    ("Phase2ZeroForgetting.lean", "lean_verificado_phase2_zero_forgetting.txt", "Phase2ZeroForgetting"),
]


def main():
    ver = subprocess.check_output([str(LEAN_BIN), "--version"], text=True).strip()
    print(f"[LEAN] {ver}")
    env = os.environ.copy()
    env["LEAN_PATH"] = str(LEAN_DIR)

    total_thms = 0
    total_negs = 0

    for fname, log_name, pfx in MODULES:
        fpath = LEAN_DIR / fname
        olean = LEAN_DIR / fname.replace(".lean", ".olean")
        proc = subprocess.run(
            [str(LEAN_BIN), "-o", str(olean), str(fpath)],
            cwd=str(LEAN_DIR), env=env, capture_output=True, text=True,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        assert proc.returncode == 0, f"{fname} FAILED (exit={proc.returncode}):\n{out}"
        assert "sorryAx" not in out, f"sorryAx in {fname}!"
        assert "native_decide" not in out, f"native_decide in {fname}!"
        assert "Classical.choice" not in out, f"Classical.choice in {fname}!"
        assert "warning:" not in out.lower(), f"Warning in {fname}:\n{out}"

        txt = fpath.read_text(encoding="utf-8")
        clean = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        declared = re.findall(r"^\s*(?:theorem|lemma)\s+([A-Za-z0-9_']+)", clean, flags=re.M)
        printed = re.findall(r"^'[A-Za-z0-9_.]+'\s+(?:depends on axioms|does not depend on any axioms)", out, flags=re.M)
        assert len(declared) == len(printed), f"Mismatch in {fname}: declared={len(declared)} vs printed={len(printed)}"

        negs = sorted(LEAN_DIR.glob(f"NegControl_{pfx}_*.lean"))
        neg_lines = []
        for nf in negs:
            np_res = subprocess.run(
                [str(LEAN_BIN), str(nf)],
                cwd=str(LEAN_DIR), env=env, capture_output=True, text=True,
            )
            nout = (np_res.stdout + " " + np_res.stderr).strip().splitlines()
            first_err = nout[0] if nout else ""
            assert np_res.returncode != 0, f"NEGATIVE CONTROL {nf.name} UNEXPECTEDLY PASSED!"
            neg_lines.append(f"[REJECTED exit={np_res.returncode}] {nf.name}: {first_err}")

        if olean.exists():
            olean.unlink()

        log_txt = (
            f"Compiler: {ver}\n"
            f"Module: {fname}\n"
            f"ExitCode: {proc.returncode}\n"
            f"DeclaredTheorems: {len(declared)}\n"
            f"PrintedAxiomAudits: {len(printed)}\n"
            f"NegativeControlsRejected: {len(neg_lines)}/{len(negs)}\n"
            f"ZeroSorry: True | ZeroNativeDecide: True | ZeroClassicalChoice: True | ZeroWarnings: True\n\n"
            f"--- LEAN KERNEL OUTPUT ---\n{out}\n\n"
            f"--- NEGATIVE CONTROLS ---\n" + ("\n".join(neg_lines) if neg_lines else "(none)") + "\n"
        )
        (LEAN_DIR / log_name).write_text(log_txt, encoding="utf-8")
        total_thms += len(declared)
        total_negs += len(neg_lines)
        print(f"  [OK] {fname:28s} | thms={len(declared):2d} (printed={len(printed):2d}) | neg_rejected={len(neg_lines)}/{len(negs)}")

    print(f"\n[PASS] ALL {len(MODULES)} LEAN 4.36.0 MODULES VERIFIED: {total_thms} theorems/lemmas, {total_negs}/{total_negs} negative controls rejected, 0 sorryAx, 0 native_decide, 0 Classical.choice, 0 warnings!")


if __name__ == "__main__":
    main()
