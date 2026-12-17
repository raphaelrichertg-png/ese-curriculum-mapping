#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_dashboard.py
Regenere mapping_results/dashboard.html a partir des verdicts courants.
Usage :  python visualize_dashboard.py
A relancer a tout moment (meme pendant le run) pour rafraichir la page.
La page est autonome (aucune connexion requise) : double-cliquer dessus
suffit pour l'ouvrir dans un navigateur.
"""
import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
JUDGMENTS = HERE / "mapping_results" / "judgments.json"
GUIDELINES = HERE / "ese_guidelines.json"
TEMPLATE = HERE / "dashboard_template.html"
OUT = HERE / "mapping_results" / "dashboard.html"

TOTAL_CHUNKS = 171          # total de chunks du referentiel
GUID_RE = re.compile(r"(D[0-9]+[ab]?-[0-9.]+)")


def build_data() -> dict:
    judgments = json.loads(JUDGMENTS.read_text(encoding="utf-8"))
    gl = json.loads(GUIDELINES.read_text(encoding="utf-8"))

    domains = [{"id": d["id"], "name": d["name"]} for d in gl["domains"]]
    guidelines = [
        {"i": c["id"], "d": d["id"], "t": c["text"]}
        for d in gl["domains"] for c in d["competencies"]
    ]

    chunks = []
    for j in judgments:
        cov = j.get("coverage") or "invalide"
        mapped = []
        for g in j.get("mapped_guidelines") or []:
            m = GUID_RE.search(str(g))
            if m:
                mapped.append(m.group(1))
        chunks.append({
            "c": cov,
            "l": j.get("level") or "",
            "g": mapped,
            "conf": j.get("confidence") or 0,
            "j": (j.get("justification") or "")[:600],
            "chap": j.get("_chapter") or "",
            "cid": j.get("_chunk_id") or "",
        })

    return {
        "generated": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "total": TOTAL_CHUNKS,
        "judged": len(judgments),
        "domains": domains,
        "guidelines": guidelines,
        "chunks": chunks,
    }


def main():
    if not JUDGMENTS.exists():
        raise SystemExit("judgments.json introuvable ; lancez d'abord le mapping.")
    template = TEMPLATE.read_text(encoding="utf-8")
    data = json.dumps(build_data(), ensure_ascii=False)
    OUT.write_text(template.replace("__DATA_JSON__", data), encoding="utf-8")
    print(f"[OK] {OUT} regenere ({OUT.stat().st_size//1024} Ko).")


if __name__ == "__main__":
    main()
