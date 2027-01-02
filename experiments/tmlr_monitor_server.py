#!/usr/bin/env python3
"""Lightweight real-time progress dashboard + token-gated Range download server for TMLR RunPod suite."""
from __future__ import annotations

import http.server
import json
import os
import re
import socketserver
import sys
from pathlib import Path
from urllib.parse import unquote

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8888
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/workspace/tmlr_out")
LOG_FILE = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/workspace/tmlr_suite.log")
DL_TOKEN = os.environ.get("DL_TOKEN", "")

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Glypton-Dendron-H2 TMLR Suite Live Monitor</title>
<style>
body{background:#0b1220;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;margin:0;padding:20px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}
.card{background:#111c33;border:1px solid #1e293b;border-radius:10px;padding:16px}
h1{margin:0 0 8px;font-size:20px;color:#5eead4} h2{margin:0 0 10px;font-size:14px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em}
table{width:100%;border-collapse:collapse;font-size:12px} th,td{padding:6px 8px;border-bottom:1px solid #1e293b;text-align:right}
th:first-child,td:first-child{text-align:left} th{color:#94a3b8}
pre{background:#060a14;border:1px solid #1e293b;border-radius:8px;padding:12px;height:360px;overflow:auto;font-size:11.5px;line-height:1.4;color:#cbd5e1}
.pill{display:inline-block;padding:2px 8px;border-radius:12px;background:#0d5c5c;color:#ccfbf1;font-size:11px;font-weight:600}
</style></head><body>
<h1>Glypton-Dendron-H2 — TMLR Journal-Hardening Suite <span id="st" class="pill">LOADING</span></h1>
<div class="grid">
  <div class="card"><h2>Stage A & B (25.5M Spanish — Untouched Sealed 3,500 Pairs)</h2>
    <table id="tblA"><thead><tr><th>Run</th><th>Params</th><th>tok/s</th><th>wiki_test</th><th>MN_sum</th><th>MN_qa</th><th>upd</th><th>d1024</th></tr></thead><tbody></tbody></table>
  </div>
  <div class="card"><h2>Stage C (154M Public ES) & Stage D (English WT-103 + LAMBADA)</h2>
    <div id="cd" style="font-size:12.5px;line-height:1.55"></div>
  </div>
</div>
<div class="card"><h2>Live Log Tail (auto-refresh 4s)</h2><pre id="log"></pre></div>
<script>
async function poll(){
  try{
    const r = await fetch('/api/status'); const d = await r.json();
    document.getElementById('st').textContent = d.completed_runs + ' runs done | ' + d.updated_utc;
    const tb = document.querySelector('#tblA tbody'); tb.innerHTML = '';
    for(const row of d.ab_rows){
      tb.innerHTML += `<tr><td>${row.run_id}</td><td>${(row.params/1e6).toFixed(2)}M</td><td>${Math.round(row.avg_tok_s)}</td><td>${row.wiki_test.toFixed(4)}</td><td><b>${row.mn_sum.toFixed(2)}%</b></td><td>${row.mn_qa.toFixed(2)}%</td><td>${row.upd.toFixed(1)}%</td><td>${row.d1024.toFixed(1)}%</td></tr>`;
    }
    let cd = '';
    if(d.stage_c){ cd += '<b>Stage C — Public Spanish (154M Frozen):</b><br><pre style="height:120px">'+JSON.stringify(d.stage_c.models,null,2)+'</pre>'; }
    if(d.stage_d){ cd += '<b>Stage D — Public English WikiText-103 + LAMBADA (GPT-2 BPE):</b><br><pre style="height:140px">'+JSON.stringify(d.stage_d,null,2)+'</pre>'; }
    document.getElementById('cd').innerHTML = cd || 'Waiting for Stages C & D...';
    const lg = document.getElementById('log'); lg.textContent = d.log_tail; lg.scrollTop = lg.scrollHeight;
  }catch(e){}
}
poll(); setInterval(poll, 4000);
</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/api/status"):
            ab_rows = []
            if OUT_DIR.exists():
                for p in sorted(OUT_DIR.glob("res_stage*.json")):
                    try:
                        r = json.loads(p.read_text(encoding="utf-8"))
                        mn = r["sealed_mara_nilo"]
                        ab_rows.append({
                            "run_id": r["run_id"],
                            "params": r["params"],
                            "avg_tok_s": r["avg_tok_s"],
                            "wiki_test": r["sealed_bpb"]["wiki_test"]["bpb"],
                            "mn_sum": mn["official_sum"]["both_ok"] * 100.0,
                            "mn_qa": mn["diag_qa"]["both_ok"] * 100.0,
                            "upd": mn["by_family_sum"].get("actualizacion_estado", {}).get("both_ok", 0.0) * 100.0,
                            "d1024": mn["memoria_by_distance_sum"].get("d1024", {}).get("both_ok", 0.0) * 100.0,
                        })
                    except Exception:
                        pass
            stage_c = None
            sc_p = OUT_DIR / "stage_c_public_spanish_154m.json"
            if sc_p.exists():
                try:
                    stage_c = json.loads(sc_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            stage_d = {}
            for p in sorted(OUT_DIR.glob("stage_d_en_*.json")):
                try:
                    r = json.loads(p.read_text(encoding="utf-8"))
                    stage_d[r["variant"]] = {
                        "wt103_test_ppl": r["wikitext103_test"]["ppl_tok"],
                        "wt103_test_bpb": r["wikitext103_test"]["bpb"],
                        "lambada_acc": r["lambada_openai"].get("exact_match"),
                        "lambada_ppl": r["lambada_openai"].get("target_ppl"),
                    }
                except Exception:
                    pass
            log_tail = ""
            if LOG_FILE.exists():
                lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
                log_tail = "\n".join(lines[-80:])
            import datetime
            payload = json.dumps({
                "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC"),
                "completed_runs": len(ab_rows) + len(stage_d),
                "ab_rows": ab_rows,
                "stage_c": stage_c,
                "stage_d": stage_d or None,
                "log_tail": log_tail,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if DL_TOKEN and self.path.startswith(f"/dl/{DL_TOKEN}/"):
            rel = unquote(self.path[len(f"/dl/{DL_TOKEN}/"):]).lstrip("/")
            if ".." in rel or rel.startswith("/"):
                self.send_error(403)
                return
            target = (OUT_DIR / rel).resolve()
            if not str(target).startswith(str(OUT_DIR.resolve())) or not target.is_file():
                self.send_error(404)
                return
            fsize = target.stat().st_size
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    s = int(m.group(1))
                    e = int(m.group(2)) if m.group(2) else fsize - 1
                    e = min(e, fsize - 1)
                    length = e - s + 1
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Range", f"bytes {s}-{e}/{fsize}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    with target.open("rb") as f:
                        f.seek(s)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(1 << 20, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                    return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(fsize))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with target.open("rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        self.send_error(404)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    print(f"[TMLR MONITOR] Serving on 0.0.0.0:{PORT} | out={OUT_DIR} | log={LOG_FILE}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
