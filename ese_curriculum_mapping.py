# -*- coding: utf-8 -*-
"""
ese_curriculum_mapping.py
=========================
Pipeline de cartographie des supports pedagogiques sur le curriculum ESE
(ESE Undergraduate Curriculum Guidelines, Baaij et al. 2024, Int Endod J).

Objectif : reutiliser les briques du projet ESE (embeddings + FAISS + juge LLM)
pour (1) affecter chaque chunk d'un corpus pedagogique (Referentiel Internat,
roneos, QCM) aux domaines/competences des guidelines ESE, (2) identifier les
domaines non couverts ou couverts plusieurs fois, et (3) produire un rapport
de couverture (matrice domaine x niveau, figures, CSV).

Connexions avec les donnees existantes du projet :
  - Corpus par defaut : les chapitres du Referentiel Internat deja extraits
    (JSON de Mahima, format {chapter_number, chapter_title, content}).
    Le decoupage en chunks (2000 caracteres, overlap 400, comme
    index_langchain.py) est fait automatiquement.
  - Guidelines : ese_guidelines.json (a saisir une fois depuis l'article
    Baaij et al. 2024 - gabarit : ese_guidelines_template.json).

Backends de jugement interchangeables (--backend) :
  - "mistral_api" : API Mistral AI (UE, pay-per-token, sans GPU) [defaut]
  - "hf_api"      : Hugging Face Inference Providers (Qwen heberge, sans GPU)
  - "local_qwen"  : Qwen3-8B en local via transformers (GPU CUDA 48 Go requis),
                    identique aux scripts de Mahima (incon.py, global_matchv6.py)

Usage rapide (test 20 chunks, sans GPU) :
    python ese_curriculum_mapping.py --limit 20
Usage complet :
    python ese_curriculum_mapping.py
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# 0. CONFIGURATION (chemins relatifs au dossier Mapping_ESE)
# ----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # meme modele que le pipeline d'incoherences
TOP_K_GUIDELINES = 5       # nb de competences ESE candidates presentees au juge
CHUNK_SIZE = 2000          # comme index_langchain.py
CHUNK_OVERLAP = 400
CHUNK_MAX_CHARS = 4000     # troncature des chunks longs avant envoi au LLM

# Connexion au corpus existant (chapitres extraits par Mahima)
DEFAULT_CORPUS = (PROJECT_ROOT / "Mahima" / "Chapter_Inconsistency" /
                  "Chapter_Inconsistency" / "Referentiel Internat_chapters.json")
DEFAULT_GUIDELINES = BASE_DIR / "ese_guidelines.json"
DEFAULT_OUTPUT = BASE_DIR / "mapping_results"

# --- Backend LLM ------------------------------------------------------------
DEFAULT_BACKEND = "mistral_api"
LOCAL_MODEL_NAME = "Qwen/Qwen3-8B"   # identique aux scripts de Mahima


def load_api_key(env_var: str) -> str:
    key = os.environ.get(env_var, "")
    if not key:
        print(f"[!] Variable d'environnement {env_var} absente : "
              f"le backend API echouera si on l'utilise.")
    return key


# ----------------------------------------------------------------------------
# 1. GUIDELINES ESE : chargement de la structure de competences
# ----------------------------------------------------------------------------
# Format attendu (gabarit : ese_guidelines_template.json) :
# {"source": "...", "levels": [...],
#  "domains": [{"id": "D01", "name": "...",
#               "competencies": [{"id": "D01-C1", "text": "..."}]}]}

def load_guidelines(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        template = BASE_DIR / "ese_guidelines_template.json"
        sys.exit(
            f"[X] {p} introuvable.\n"
            f"    Copiez {template} vers ese_guidelines.json et completez-le\n"
            f"    depuis l'article Baaij et al. 2024 (ESE Curriculum Guidelines).\n"
        )
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    n_comp = sum(len(d.get("competencies", [])) for d in data["domains"])
    print(f"[1] Guidelines chargees : {len(data['domains'])} domaines, "
          f"{n_comp} competences, niveaux = {data.get('levels')}")
    return data


def guideline_texts(guidelines: dict):
    """Aplatit les competences en liste embeddable."""
    items = []
    for dom in guidelines["domains"]:
        dom_id, dom_name = dom["id"], dom["name"]
        for comp in dom.get("competencies", []):
            text = comp["text"] if isinstance(comp, dict) else str(comp)
            comp_id = (comp.get("id", f"{dom_id}-C?") if isinstance(comp, dict)
                       else f"{dom_id}-C?")
            items.append({
                "guideline_id": comp_id,
                "domain_id": dom_id,
                "domain_name": dom_name,
                "text": f"{dom_name}. {text}",
            })
    return items


# ----------------------------------------------------------------------------
# 2. CORPUS : chargement + decoupage en chunks (meme regles que le projet)
# ----------------------------------------------------------------------------

def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Decoupage glissant, comme CharacterTextSplitter du projet."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_corpus(path: str) -> list:
    """Accepte : JSON de chapitres (Mahima) ou JSON de chunks existant
    ({filename, content, chapter, chunk_id, ...}). Retourne des chunks."""
    p = Path(path)
    if not p.exists():
        sys.exit(f"[X] Corpus introuvable : {p}")
    with open(p, encoding="utf-8") as f:
        docs = json.load(f)
    chunks = []
    for i, doc in enumerate(docs):
        content = doc.get("content", "")
        chapter = (doc.get("chapter_title") or doc.get("chapter")
                   or doc.get("metadata", {}).get("chapter", "n/a"))
        filename = doc.get("filename", p.stem)
        # si le doc porte deja un chunk_id, on le garde tel quel
        if "chunk_id" in doc:
            chunks.append(doc)
            continue
        for c_idx, part in enumerate(split_text(str(content))):
            chunks.append({
                "filename": filename,
                "chapter": chapter,
                "chunk_id": f"{filename[:30]}|{chapter[:30]}|{c_idx}",
                "content": part,
            })
    print(f"[2] Corpus charge et decoupe : {len(chunks)} chunks "
          f"({len(docs)} documents, size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ----------------------------------------------------------------------------
# 3. EMBEDDING + FAISS (meme brique que le pipeline d'incoherences)
# ----------------------------------------------------------------------------

def build_embeddings(texts: list, model_name: str = EMBEDDING_MODEL):
    """CPU-compatible ; sur gros corpus, comptez quelques minutes."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, show_progress_bar=True, batch_size=64,
                       normalize_embeddings=True)
    return np.asarray(emb, dtype="float32")


def build_faiss_index(emb: np.ndarray):
    import faiss
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosinus (vecteurs normalises)
    index.add(emb)
    return index


def retrieve_candidates(guid_items, guid_index, corpus_emb, top_k=TOP_K_GUIDELINES):
    """Pour chaque chunk, les top-k competences ESE les plus proches."""
    D, I = [], []
    B = 256
    for s in range(0, len(corpus_emb), B):
        d, i = guid_index.search(corpus_emb[s:s + B], top_k)
        D.append(d)
        I.append(i)
    D, I = np.vstack(D), np.vstack(I)
    candidates = []
    for row_i in range(len(corpus_emb)):
        cands = []
        for rank, (dist, gidx) in enumerate(zip(D[row_i], I[row_i]), start=1):
            g = guid_items[gidx]
            cands.append({
                "rank": rank,
                "similarity": float(dist),
                "guideline_id": g["guideline_id"],
                "domain_id": g["domain_id"],
                "domain_name": g["domain_name"],
                "guideline_text": g["text"],
            })
        candidates.append(cands)
    return candidates


# ----------------------------------------------------------------------------
# 4. JUGE LLM : affectation chunk -> domaine ESE (3 backends interchangeables)
# ----------------------------------------------------------------------------

JUDGE_PROMPT = """You are a dental education expert mapping teaching content
onto the ESE Undergraduate Curriculum Guidelines for Endodontology.

## Candidate ESE guideline items (ranked by semantic similarity)
{candidates_block}

## Teaching content to map
Filename: {filename}
Chapter: {chapter}

Content:
{content}

## Task
For the teaching content above, decide:
1. Which ESE guideline item(s) it actually covers (0, 1 or several).
2. The study level: one of {levels}.
3. A coverage verdict: "full", "partial" or "none" (relative to the mapped
   guideline items).

Be strict: content only mentioning a topic in passing is "partial", and
content with no substantive link to any guideline item must map to none.

Answer in JSON only, no prose:
{{
  "mapped_guidelines": ["<guideline_id>", ...],
  "domains": ["<domain_id>", ...],
  "level": "<one of {levels}>",
  "coverage": "<full|partial|none>",
  "confidence": <float 0-1>,
  "justification": "<max 2 sentences>"
}}"""


def format_prompt(chunk: dict, cands: list, levels: list) -> str:
    cands_block = "\n".join(
        f"- [{c['guideline_id']} | domain {c['domain_id']}] "
        f"(similarity {c['similarity']:.3f}) {c['guideline_text']}"
        for c in cands
    )
    return JUDGE_PROMPT.format(
        candidates_block=cands_block,
        filename=chunk.get("filename", "unknown"),
        chapter=chunk.get("chapter", "n/a"),
        content=str(chunk.get("content", ""))[:CHUNK_MAX_CHARS],
        levels=", ".join(levels),
    ) + "\n\n/no_think"


def extract_json(text: str) -> dict:
    """Recupere le premier objet JSON de la reponse (tolerant aux balises)."""
    text = text.strip()
    if "```" in text:
        for part in text.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break
    if "{" not in text:
        return {}
    # Scan de TOUS les objets JSON a accolades equilibrees du texte : le
    # raisonnement de Qwen peut contenir des accolades (brouillons de JSON)
    # AVANT le verdict final, et il peut aussi ajouter du texte APRES. On
    # prend le premier objet parsable qui contient la cle attendue
    # ("coverage"), sinon le premier objet parsable tout court.
    objs = []
    depth, in_str, esc, obj_start = 0, False, False, -1
    for k, c in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            if depth == 0:
                obj_start = k
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and obj_start != -1:
                objs.append(text[obj_start:k + 1])
                obj_start = -1
    parsed = []
    for cand in objs:
        try:
            parsed.append(json.loads(cand))
        except json.JSONDecodeError:
            continue
    for o in parsed:
        if isinstance(o, dict) and "coverage" in o and "mapped_guidelines" in o:
            return o
    for o in parsed:
        if isinstance(o, dict) and "coverage" in o:
            return o
    for o in parsed:
        if isinstance(o, dict):
            return o
    return {}


class MistralJudge:
    """Backend 1 : API Mistral AI (UE, sans GPU). pip install mistralai"""

    def __init__(self, model="mistral-small-latest", temperature=0.1):
        load_api_key("MISTRAL_API_KEY")
        from mistralai import Mistral
        self.client = Mistral()
        self.model = model
        self.temperature = temperature

    def __call__(self, prompt: str) -> str:
        resp = self.client.chat.complete(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


class HfJudge:
    """Backend 2 : Hugging Face Inference Providers (Qwen heberge, sans GPU)."""

    def __init__(self, model="Qwen/Qwen3-32B", temperature=0.1):
        load_api_key("HF_TOKEN")
        from huggingface_hub import InferenceClient
        self.client = InferenceClient(model=model, token=os.environ["HF_TOKEN"])
        self.temperature = temperature

    def __call__(self, prompt: str) -> str:
        return self.client.chat_completion(
            model=self.client.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        ).choices[0].message.content or ""


class LocalQwenJudge:
    """Backend 3 : Qwen3-8B en local, identique a incon.py / global_matchv6.py.
    Necessite un GPU CUDA (ideal 48 Go, comme au labo)."""

    def __init__(self, model_name=LOCAL_MODEL_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="cuda"
        )
        print(f"[3] Modele local charge : {model_name} "
              f"sur {next(self.model.parameters()).device}")

    def __call__(self, prompt: str) -> str:
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=512,
                                  temperature=0.1, do_sample=True)
        self.torch.cuda.empty_cache()
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LmStudioJudge:
    """Backend 4 : LM Studio en local (API compatible OpenAI, port 1234).
    Charger p.ex. Qwen3-8B (quantise GGUF Q4 ~6-8 Go VRAM) dans LM Studio
    et activer "Start Server" (Developer / Local Server). 100 % local :
    aucun document ne quitte la machine. Suffisant pour le mapping ;
    trop lent pour la detection d'incoherences a grande echelle."""

    def __init__(self, model=None, temperature=0.1, base_url=None):
        import requests
        self.requests = requests
        # LM Studio 0.3.x : http://localhost:1234/v1 ; certaines versions
        # utilisent un port dynamique (voir Developer > Status dans LM Studio).
        # Configurable via --base-url ou la variable LLM_BASE_URL.
        base_url = base_url or os.environ.get(
            "LLM_BASE_URL", "http://localhost:1234/v1")
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.temperature = temperature
        self.model = model or self._first_loaded_model()

    def _first_loaded_model(self) -> str:
        # si aucun nom de modele fourni, recuperer celui charge dans LM Studio
        # ATTENTION : ne jamais selectionner un modele d'embeddings
        # (ex. nomic-embed-text) : il ne sait pas faire du chat et renvoie 400.
        try:
            r = self.requests.get(self.base_url + "/models",
                                   timeout=5).json()
            for m in r["data"]:
                mid = m["id"].lower()
                if "embed" not in mid:
                    return m["id"]
            return "local-model"  # LM Studio accepte souvent ce placeholder
        except Exception:
            return "local-model"  # LM Studio accepte souvent ce placeholder

    def __call__(self, prompt: str) -> str:
        # Qwen3/3.5 : desactiver le mode "thinking" (traces de raisonnement
        # de plusieurs milliers de tokens) : on ne veut que le verdict JSON.
        # Si le modele ne supporte pas ce parametre, il est ignore sans erreur.
        resp = self.requests.post(self.url, json={
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False},
            # Budget explicite : kv_unified partage 24576 tokens entre les
            # slots. Avec ~1500 tokens de prompt et 2 workers, 8192 tokens de
            # generation par requete restent dans le budget (~2 x 9700 < 24576)
            # tout laissant au modele de quoi penser PUIS ecrire son JSON.
            "max_tokens": 8192,
        }, timeout=3600)
        if resp.status_code != 200:
            # le corps de la reponse contient la vraie cause (ex. contexte)
            raise RuntimeError(f"HTTP {resp.status_code} : {resp.text[:300]}")
        choice = resp.json()["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        # Thinking inacheve : le modele a epuise ses tokens en raisonnement
        # sans jamais ecrire le JSON. On le signale proprement (verdict en
        # erreur, rejoue a la prochaine reprise) plutot que de parser le
        # raisonnement par erreur.
        if not content.strip() and reasoning.strip():
            finish = choice.get("finish_reason", "?")
            raise RuntimeError(
                f"thinking inacheve (content vide, finish_reason={finish}, "
                f"{len(reasoning)} caracteres de raisonnement)")
        # certains modeles renvoient le contenu dans "content", d'autres
        # cumulent content + reasoning_content
        return content + reasoning


JUDGES = {
    "mistral_api": MistralJudge,
    "hf_api": HfJudge,
    "lmstudio": LmStudioJudge,
    "local_qwen": LocalQwenJudge,
}


def judge_corpus(chunks, candidates, levels, backend, out_path: Path,
                 limit=None, model=None, base_url=None, results=None):
    if backend == "lmstudio":
        judge = JUDGES[backend](model=model, base_url=base_url)
        # afficher explicitement le modele juge et la fenetre de contexte
        try:
            info = judge.requests.get(judge.base_url + "/models", timeout=5).json()
            print(f"    Modeles vus par LM Studio : "
                  f"{[m['id'] for m in info['data']]}")
        except Exception:
            pass
        print(f"    Modele juge utilise : {judge.model}")
    else:
        judge = JUDGES[backend](model=model) if model else JUDGES[backend]()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # aligner la longueur : un None = chunk pas encore juge (ou ecarte).
    # On garde tous les verdicts valides deja presents (reprise "par trou"),
    # on ne rejoue que les chunks manquants.
    results = list(results) if results else []
    n = len(chunks) if limit is None else min(limit, len(chunks))
    results = results[:n]
    while len(results) < n:
        results.append(None)
    todo = [i for i in range(n) if results[i] is None]
    # 2 workers max : le cache KV de LM Studio est unifie (kv_unified),
    # le budget de contexte (24576) est partage entre les requetes en cours.
    # Avec ~8500 tokens max par requete (prompt + thinking), 2 requetes
    # simultanees tiennent ; 4 depasseraient le budget ("Context size
    # has been exceeded").
    workers = min(2, len(todo)) if len(todo) > 1 else 1
    t0 = time.time()

    def judge_one(i):
        chunk, cands = chunks[i], candidates[i]
        prompt = format_prompt(chunk, cands, levels)
        try:
            raw = judge(prompt)
            verdict = extract_json(raw)
            # Un verdict vide (JSON introuvable/invalide) doit etre une erreur,
            # sinon il passe pour un verdict "none" valide a la reprise.
            if "coverage" not in verdict or "mapped_guidelines" not in verdict:
                verdict = {"error": "reponse non parsable: " + raw[:300]}
        except Exception as e:  # reseau, quota, JSON invalide...
            verdict = {"error": str(e)}
        verdict["_chunk_id"] = chunk.get("chunk_id", i)
        verdict["_filename"] = chunk.get("filename", "unknown")
        verdict["_chapter"] = chunk.get("chapter", "n/a")
        verdict["_candidates"] = [c["guideline_id"] for c in cands]
        return verdict

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Batches ordonnes sur la liste des chunks restant a juger
        BATCH = workers
        done = 0
        j = 0
        while j < len(todo):
            batch = todo[j:j + BATCH]
            for i, verdict in zip(batch, pool.map(judge_one, batch)):
                results[i] = verdict
                done += 1
                if done % 10 == 0 or done == len(todo) or done == 1:
                    elapsed = time.time() - t0
                    print(f"    [{done}/{len(todo)} restants] {elapsed:.0f}s "
                          f"({elapsed / done:.1f}s/chunk)", flush=True)
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)
            j += len(batch)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[4] Jugements LLM sauvegardes : {out_path}")
    return results


# ----------------------------------------------------------------------------
# 5. RAPPORT DE COUVERTURE
# ----------------------------------------------------------------------------

def coverage_report(results, guidelines, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = guidelines.get("levels", [])
    domain_names = {d["id"]: d["name"] for d in guidelines["domains"]}

    matrix = defaultdict(lambda: defaultdict(int))
    full, partial = defaultdict(int), defaultdict(int)
    for r in results:
        if not r or r.get("coverage") == "none" or r.get("error"):
            continue
        for dom in r.get("domains", []):
            lvl = r.get("level", "unknown")
            matrix[dom][lvl] += 1
            if r.get("coverage") == "full":
                full[dom] += 1
            elif r.get("coverage") == "partial":
                partial[dom] += 1

    covered = set(matrix.keys())
    missing = [d for d in domain_names if d not in covered]
    totals = {d: sum(v.values()) for d, v in matrix.items()}
    duplicates = sorted(totals.items(), key=lambda kv: -kv[1])

    import csv
    csv_path = out_dir / "coverage_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["domain_id", "domain_name"] + levels
                   + ["total", "full", "partial"])
        for d, name in domain_names.items():
            row = [d, name] + [matrix[d].get(l, 0) for l in levels]
            w.writerow(row + [sum(matrix[d].values()), full[d], partial[d]])
    print(f"[5] Matrice : {csv_path}")

    missing_path = out_dir / "missing_domains.txt"
    with open(missing_path, "w", encoding="utf-8") as f:
        f.write("Domaines ESE sans couverture detectee dans le corpus :\n")
        for d in missing:
            f.write(f"  - {d} {domain_names[d]}\n")
    print(f"[5] Domaines manquants : {missing_path} ({len(missing)} manquants)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dom_ids = list(domain_names.keys())
        M = np.array([[matrix[d].get(l, 0) for l in levels] for d in dom_ids])
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(dom_ids))))
        im = ax.imshow(M, aspect="auto", cmap="Greens")
        ax.set_xticks(range(len(levels)), levels, rotation=30, ha="right")
        ax.set_yticks(range(len(dom_ids)), dom_ids, fontsize=7)
        for i in range(len(dom_ids)):
            for j in range(len(levels)):
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=7)
        fig.colorbar(im, label="nb de chunks mappes")
        ax.set_title("Couverture du corpus vs ESE Undergraduate Curriculum Guidelines")
        fig.tight_layout()
        fig_path = out_dir / "coverage_heatmap.png"
        fig.savefig(fig_path, dpi=200)
        print(f"[5] Heatmap : {fig_path}")
    except ImportError:
        print("[5] matplotlib absent : heatmap sautee (pip install matplotlib)")

    return {"matrix": dict(matrix), "missing": missing, "totals": totals,
            "duplicates": duplicates}


# ----------------------------------------------------------------------------
# ORCHESTRATEUR
# ----------------------------------------------------------------------------

def run(args):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    guidelines = load_guidelines(args.guidelines)
    levels = guidelines.get("levels", ["preclinical", "clinical", "advanced"])
    guid_items = guideline_texts(guidelines)
    chunks = load_corpus(args.corpus)

    print(f"[3] Embedding de {len(guid_items)} competences ESE + "
          f"{len(chunks)} chunks ({EMBEDDING_MODEL})...")
    guid_emb = build_embeddings([g["text"] for g in guid_items])
    guid_index = build_faiss_index(guid_emb)
    corpus_emb = build_embeddings([str(c.get("content", "")) for c in chunks])

    candidates = retrieve_candidates(guid_items, guid_index, corpus_emb,
                                     top_k=args.top_k)
    judged_path = out_dir / "judgments.json"
    if args.resume and judged_path.exists():
        # Securite : sauvegarder la version precedente AVANT d'ecrire dedans,
        # pour ne jamais perdre de verdicts valides (ex: bug ou coupure).
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = out_dir / f"judgments_prev_{stamp}.json"
        try:
            backup_path.write_bytes(judged_path.read_bytes())
            print(f"[4] Sauvegarde de securite : {backup_path.name}")
        except OSError as e:
            print(f"[!] Sauvegarde impossible ({e}) ; on continue.")
        with open(judged_path, encoding="utf-8") as f:
            results = json.load(f)
        # Reprise "par trou" : on garde TOUS les verdicts valides (meme apres
        # une erreur), on ne rejoue que les chunks en erreur ou manquants.
        kept, errors = [], 0
        for r in results:
            if r is not None and not r.get("error"):
                kept.append(r)
            else:
                kept.append(None)
                if r is not None:
                    errors += 1
        if errors:
            print(f"[4] {errors} jugements en erreur ecartes (a rejouer) ; "
                  f"les verdicts valides sont conserves")
        print(f"[4] Reprise : {sum(1 for r in kept if r is not None)} "
              f"jugements deja faits")
        results = kept
        if any(r is None for r in results) or len(results) < len(chunks):
            results = judge_corpus(chunks, candidates, levels, args.backend,
                                   judged_path, limit=args.limit,
                                   model=args.model, base_url=args.base_url,
                                   results=results)
    else:
        results = judge_corpus(chunks, candidates, levels, args.backend,
                              judged_path, limit=args.limit, model=args.model,
                              base_url=args.base_url)

    coverage_report(results, guidelines, out_dir)
    print("[OK] Mapping termine. Livrables dans :", out_dir.resolve())


def main():
    ap = argparse.ArgumentParser(
        description="Mapping des supports pedagogiques sur le curriculum ESE")
    ap.add_argument("--guidelines", default=str(DEFAULT_GUIDELINES),
                    help="JSON des domaines/competences ESE (Baaij 2024)")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS),
                    help="JSON de chapitres/chunks (defaut: Referentiel Internat)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--backend", default=DEFAULT_BACKEND, choices=list(JUDGES.keys()))
    ap.add_argument("--base-url", default=None,
                    help="URL de base du backend (ex LM Studio: "
                         "http://localhost:60156/v1 ; defaut: LLM_BASE_URL "
                         "ou http://localhost:1234/v1)")
    ap.add_argument("--model", default=None,
                    help="ex: mistral-small-latest, Qwen/Qwen3-32B")
    ap.add_argument("--top-k", type=int, default=TOP_K_GUIDELINES)
    ap.add_argument("--limit", type=int, default=None,
                    help="Limiter le nb de chunks (test a petite echelle)")
    ap.add_argument("--resume", action="store_true",
                    help="Reprendre un run interrompu (judgments.json conserve)")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
