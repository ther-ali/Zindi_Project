# GenAI for Good Challenge: Cities Edition — Team Plan

Track chosen: **Rivne, Ukraine: Energy Advisory AI Assistant** ("Unlocking Energy Efficiency Investments").
Written 2026-11-28. **Hard deadline: 13 Dec 2026, 23:59 EST.** That leaves 15 days.

## 1. What we actually have to submit (Phase 1)

Phase 1 has **two mandatory parts. Both are due 13 Dec 23:59 EST.** Missing either one disqualifies the team.

| # | Part | Where | Who judges it |
|---|------|-------|---------------|
| A | **Narrative proposal** (our Rivne solution concept) | IEEE funding portal (grantinterface.com, urlkey `ieeecorporate`). Use the portal's preview link to see the questions first. | Expert panel: Use-case alignment 20%, Impact 25%, Team capability 20%, Technical approach 35% (which must cover how we use **GENIE AI**) |
| B | **Technical assessment** (Q&A system) | Zindi | LLM judge. Only the **top 100** on the leaderboard go on to the panel. |

> ⚠️ **The Zindi technical assessment is NOT energy-only.** The test questions cover all three
> domains: transport, buildings/energy and urban greenery. The final score averages the three
> domains equally, so our Q&A system has to be general. The Rivne choice matters only in the narrative.

### Zindi technical-assessment rules that shape the design
- **One generative model, ≤ 3B parameters.** Quantisation does not reduce the parameter count.
  Candidates are Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct and Qwen3-1.7B/Qwen2.5-1.5B (for speed).
- **≤ 15 model calls and ≤ 12,000 generated tokens per question.** This includes thinking, retries and self-checks.
- Embeddings, rerankers, OCR, GIS and calculators are allowed if they are **not generative**.
- **No training or fine-tuning on Test questions or Test sources.** They are inference-only.
- Open-source tools only, with no paid APIs. Set random seeds. The top 100 must hand over runnable code within 48 h.
- **1 submission per day and 20 in total.** About 15 are usable before close, so don't waste any.
- External datasets: email the organisers by **30 Nov 2026** (subject "GenAI for Good Challenge: Dataset proposal").
- Scoring per question element: `0.8 × correctness + 0.2 × correctness × evidence`.
  → Answer accuracy is 80%. Citations are worth 20%, but they only score when the answer is correct.
  → Saying "the information is insufficient" is sometimes the correct answer.

### Data (Zindi Data page, requires sign-in)
`Train.csv` (dev Qs with answers and evidence, small: 9.7 KB), `Test.csv` (385 KB), `SampleSubmission.md`
(Markdown format), `StarterNotebook.ipynb`, `SourceManifest.csv`, `AllowedDatasets.csv`, and the source
materials: PDFs, spreadsheets, maps and spatial data. One 3D-BAG JSON file is 437 MB.
→ **Action:** one teammate signs in on Zindi, joins as a team, downloads everything into `data/`
(see `data/README.md`).

## 2. Timeline (15 days)

| Dates | Technical track (Zindi) | Narrative track (portal) |
|-------|------------------------|--------------------------|
| **Sat 29 – Sun 30 Nov** | Download data. Run StarterNotebook. Study Train.csv question types and the SampleSubmission format. Get the baseline pipeline (this repo) running end-to-end. **Make submission #1** (baseline) to validate the format. | Open the portal preview and copy the questions into `narrative/`. Decide on any extra dataset to request (**deadline 30 Nov**). |
| **Mon 1 – Fri 5 Dec** | Source parsing per format (PDF pages, sheet cells, GeoJSON features). Hybrid retrieval with BM25, embeddings and a reranker. A question router that sends each question to text-RAG, table/pandas, spatial/geopandas or a calculation tool. Evidence formatting. One submission per day, A/B tested against the local Train eval. | First full draft of all sections. Include a GENIE AI section. |
| **Sat 6 – Wed 10 Dec** | Error analysis by domain and question type. "Insufficient information" handling. Unit and tolerance checks. Model choice (3B vs 1.5B). Budget guard verification. | Review and edit. Team bios. Diagrams. Rivne-specific impact metrics. |
| **Thu 11 – Fri 12 Dec** | Freeze. Pick **2 final submissions**. Clean the code for reproducibility (seeds, versions, README). | Final proofread. **Submit narrative on 12 Dec**, one day early. |
| **Sat 13 Dec** | Buffer only. Closes at 23:59 EST, which is 07:59 Sun 14 Dec in Baghdad/Riyadh time (UTC+3). | Buffer only |

After Phase 1, the panel picks up to 20 semi-finalists (notification by 28 Feb 2027). Phase 2 is the
Use Case Sprint workshops and a revised proposal. Then 9 finalists (3 per city) each get a **$10k**
prototype grant. One winner per city then gets **up to $30k** to pilot through 31 Dec 2027.

## 3. Suggested split for 4 people

1. **Pipeline lead**: `src/zindi_qa/pipeline.py`, LLM backend, budget guard, submissions.
2. **Retrieval and parsing**: PDF/DOCX/XLSX/CSV parsing, chunking, hybrid search, evidence IDs.
3. **Structured and spatial tools**: pandas table QA, geopandas/shapely for spatial questions, unit-aware calculators.
4. **Narrative and evaluation**: owns the narrative proposal and the Rivne domain research, runs local Train eval and error analysis.

## 4. Rivne use case (for the narrative and for later phases)

MVP features asked for by the city:
1. Guided building profile: a questionnaire covering type, age, floors, heating and bill consumption, which flags missing info.
2. Measure comparison: grounded in Ukrainian state standards (DBN/DSTU), energy audits and past projects.
3. Indicative cost, effect and payback, clearly labelled as preliminary (not an energy audit).
4. Exportable PDF report: profile, data completeness, measures, cost and effect, financing notes and next steps.

Optional features: assisted-use mode for municipal staff, a financing explainer (e.g. Ukraine's Energy
Efficiency Fund), an SME track (solar plus battery vs generator), a municipal building track, and a
citywide anonymised demand overview.

Personas: **Olena** (city advisor, 22 years), **Andriy** (homeowner-association chair), **Iryna** (bakery owner, outages, generator).

Principles: the tool must distinguish *verified records / user-reported / reference assumptions / calculated results*.
Numbers must come from approved calculation logic, not from the LLM. Data completeness, uncertainty and
source dates must always be shown. → The architecture we build for Zindi (retrieval, deterministic
tools and cited answers from a small open model) maps directly onto this, so we should say so in the narrative.
