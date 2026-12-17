# -*- coding: utf-8 -*-
"""
fix_incomplete_verdicts.py
==========================
Nettoie judgments.json des entrees "fantomes" : des chunks dont l'entree ne
contient que les metadonnees (_chapter, _chunk_id...) sans verdict reel
(pas de cle "coverage"). Ces entrees datent des interruptions des premieres
sessions (ancien code) et sont comptees comme "deja faites" par la reprise
alors qu'elles n'ont jamais ete jugees.

Le script :
  1. fait une sauvegarde horodatee de judgments.json ;
  2. remet a None (a rejouer) toute entree non nulle, sans "error",
     et sans "coverage" ;
  3. affiche le nombre d'entrees remises a faire.

Usage (APRES la fin d'un run, jamais pendant) :
    python fix_incomplete_verdicts.py

Puis relancer le mapping de base, qui ne rejouera que ces chunks :
    python ese_curriculum_mapping.py --backend lmstudio --resume --model qwen3.5-4b
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGED = HERE / "mapping_results" / "judgments.json"


def main():
    if not JUDGED.exists():
        raise SystemExit(f"[X] Introuvable : {JUDGED}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = JUDGED.with_name(JUDGED.stem + f"_prev_fix_{ts}.json")
    shutil.copy(JUDGED, backup)
    print(f"[1] Sauvegarde de securite : {backup.name}")

    with open(JUDGED, encoding="utf-8") as f:
        results = json.load(f)

    total = len(results)
    n_valid = n_error = n_ghost = n_todo = 0
    for i, r in enumerate(results):
        if r is None:
            n_todo += 1
        elif r.get("error"):
            n_error += 1
        elif "coverage" in r:
            n_valid += 1
        else:
            # entree fantome : metadonnees sans verdict -> a rejouer
            results[i] = None
            n_ghost += 1
            n_todo += 1

    with open(JUDGED, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    print(f"[2] Verdicts valides conserves : {n_valid}")
    print(f"    Entrees en erreur (deja gerees par la reprise) : {n_error}")
    print(f"    Entrees fantomes remises a faire : {n_ghost}")
    print(f"    Total a rejouer au prochain run : {n_todo}/{total}")
    if n_ghost:
        print("[OK] Relance maintenant :")
        print("     python ese_curriculum_mapping.py --backend lmstudio "
              "--resume --model qwen3.5-4b")
    else:
        print("[OK] Rien a corriger : toutes les entrees contiennent "
              "un verdict ou une erreur explicite.")


if __name__ == "__main__":
    main()
