# Contributing to Glypton-Dendron-H2

Thank you for your interest in **Glypton-Dendron-H2**.

## Scientific Integrity Standards

1. **Zero Data Leakage:** Any benchmark additions must enforce strict disjointness between training entities/documents and evaluation/sealed splits with automated overlap assertions.
2. **Pre-Registered Protocols:** Report all pre-registered gates (both passes and failures) and comparator advantages transparently alongside exact paired statistical tests (McNemar / Wilson 95% CIs).
3. **Formal Verification Hygiene:** All Lean 4 modules must compile cleanly under pure `Init` (zero Mathlib, zero `sorryAx`, zero `native_decide`, zero compiler warnings) with explicit `#print axioms` and falsified negative controls.
4. **Reproducibility:** Verify changes locally before opening a pull request:
   ```bash
   python scripts/verify_all.py
   ```
