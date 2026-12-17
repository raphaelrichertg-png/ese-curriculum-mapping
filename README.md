# ESE Curriculum Mapping

Curriculum mapping of a national endodontic reference textbook (CNEOC, France) against the **ESE Undergraduate Curriculum Guidelines** (Baaij et al. 2024), using small language models that run entirely locally.

Supported by the **ESE Annual Education Grant 2024** (European Society of Endodontology), project *"Empowering Educators with AI: Utilizing Small Language Models for Classifying Educational Content and Understanding Curricula in Restorative Dentistry and Endodontics"* — R. Richert, Lyon Dental Faculty / LaMCoS, INSA Lyon.

## Interactive dashboard

The mapping results are available as an interactive dashboard (coverage grid per competency, per-chapter table, search): open [index.html](index.html) directly, or browse it online once GitHub Pages is enabled for this repository.

## What this repository contains

| File | Description |
|---|---|
| `index.html` | Interactive dashboard of the mapping results (self-contained, open in any browser) |
| `ese_curriculum_mapping.py` | Full pipeline: corpus chunking, sentence embeddings, FAISS retrieval (top-5), LLM judge with structured verdicts (full / partial / none, targeted level, confidence, justification), resumable processing |
| `ese_guidelines.json` | The 150 ESE undergraduate competencies structured into 3 domains (D1, D2a, D2b) |
| `visualize_dashboard.py` + `dashboard_template.html` | Dashboard generation from the mapping results (the template is a build input, not the dashboard itself) |
| `fix_incomplete_verdicts.py` | Maintenance utility: detects entries without a valid verdict and re-queues them |
| `requirements.txt` | Dependencies |

## Results (December 2026)

- 170 of the 171 passages of the textbook judged (99%)
- 123 passages mapped to at least one ESE competency (72%): 31 full, 92 partial
- 47 passages (28%) with no substantive link to the ESE guidelines (content specific to restorative dentistry or the French curriculum)
- 150 passage-to-competency links; mean verdict confidence 0.77
- Coverage strongly uneven across domains: D1 and D2a largely covered, D2b (surgical and post-treatment endodontics) weakly covered

The verdicts have not yet been validated by expert educators; expert validation is planned for February-April 2027.

## Method

Each passage (2,000-character chunks, 400-character overlap) is paired with the five most similar ESE competencies via semantic retrieval (all-MiniLM-L6-v2, FAISS), then a small language model (Qwen 4B, run locally) returns a structured verdict: covered competencies, targeted level (be competent at / have knowledge of / be familiar with), coverage level (full / partial / none), confidence score and a short justification. The whole process runs on a single desktop computer, without any external service, and every verdict is traceable to its source passage.

## Usage

```bash
pip install -r requirements.txt
# Provide the corpus in the location expected by ese_curriculum_mapping.py (see CONFIG in the script)
python ese_curriculum_mapping.py --backend lmstudio --resume --model <model-name>
python visualize_dashboard.py
```

The judge can also run through the Mistral API or a local LM Studio server; see the backends in `ese_curriculum_mapping.py`.

**Note on data:** the CNEOC textbook corpus (copyrighted) is **not** included in this repository. The dashboard ships with the aggregated results only. To reproduce the full run on your own teaching material, point the corpus path to your own documents.

## Citation

Baaij A, Kruse C, Whitworth J, Jarad F. European Society of Endodontology Undergraduate Curriculum Guidelines for Endodontology. *International Endodontic Journal* 2024;57(8):982-995. doi:10.1111/iej.14064

## License

Code released for educational and research purposes; a formal open-source license will be added with the official project release (2027).
