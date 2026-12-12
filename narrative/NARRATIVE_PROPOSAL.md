# Narrative proposal: Rivne Energy Advisor (working title)

GenAI for Good Challenge: Cities Edition, Phase 1. Use case: **Energy Advisory AI Assistant, Rivne, Ukraine**.
Submit on the IEEE Funding Portal (grantinterface.com, urlkey `ieeecorporate`) by **13 Dec 2026, 23:59 EST**.

> **How to use this draft**
> - The portal groups its questions by the four scoring criteria. Paste each section below into the questions of the same criterion, and trim to the portal's length limits (open "Preview" first to see them).
> - Fill every `[bracketed]` item. Do not invent experience: write what each member has actually done.
> - Team names and emails go only in the portal's team fields, not in the narrative answers (Official Rules, section 16).
> - Sources used: the Rivne use-case brief, the Official Rules, the FAQ (Nov 2026) and the GENIE.AI documentation (genie-ai-7e342b.opensource.unicc.org/docs).

---

## Summary (about 100 words)

Rivne Energy Advisor is an open-source assistant, built on the GENIE AI framework, that takes residents, homeowner associations (HOAs), small businesses and city advisors from a short building profile to preliminary measures, indicative cost, effect and payback, financing routes and a ready-to-share report. The language model only collects information, explains and cites: every number comes from a deterministic calculation engine and a measure catalogue approved by the city's experts. Every value is tagged as a verified record, user-reported, a reference assumption or a calculated result, with its source date, uncertainty range and the profile's completeness. The assistant is Ukrainian-first, works on a phone and keeps working through outages.

---

## 1. Use Case Alignment (20%)

**The problem we are solving.** Rivne's Energy Efficiency Office and Office for Decarbonisation give impartial first-stage advice by hand, and much of their time goes on the same starting questions. Residents, HOAs and SMEs want to cut costs and survive outages but do not know what to gather, which measures are realistic or what they cost. That delay at the pre-project stage means fewer financing applications get prepared. The war adds urgency: outages are frequent, energy costs are high, and the city pays the gap between heat tariffs and the real cost of heat, so every kWh saved also saves the city budget.

**How each MVP feature answers it.**

| Brief feature | What we build | Who it helps |
| --- | --- | --- |
| Guided building profile | A short questionnaire in Ukrainian (form or chat): building type, age, floors, heating system, bills. It pre-fills from municipal records where they exist and flags what is missing. | Andriy gathers his building's data once; Olena receives complete requests. |
| Measure comparison | Typical measures that apply to the profile, drawn from Ukrainian state standards (DBN/DSTU), energy audits and verified past projects. The user compares 2 or 3 scenarios side by side. | Andriy compares affordable packages for co-owners; Iryna compares PV, battery, PV plus battery and her current generator. |
| Indicative cost and effect | Cost, saving and payback as ranges, computed by approved formulas and labelled "preliminary, not an energy audit". | Every user gets realistic expectations before meeting a contractor or bank. |
| Exportable report | A PDF or DOCX report: profile, data completeness, chosen measures, indicative cost and effect, financing notes, next steps, sources. | Users bring a structured request to the offices, contractors and banks. |

**Optional features we plan to cover:** an assisted-use mode in which authorised advisors open a profile with the user's permission and help complete or verify it; a plain-language financing explainer built from a dated catalogue of national and municipal programmes, including the Energy Efficiency Fund; an SME track for premises (not production processes); a municipal-building track that uses the city's building records; and a citywide overview of anonymised demand.

**Beyond money.** Users can weigh indoor comfort (low temperatures and damp during a short heating season) and outage resilience alongside savings, as the brief asks.

---

## 2. Impact Potential (25%)

**Expected value for the city.** Advisors spend less time on repeat first-stage questions and more on complex cases and real applications. Requests reach the offices, contractors and banks complete and comparable. Advisory knowledge that today sits with individual specialists is kept in a shared, maintained catalogue, so staff changes are less disruptive. Lower consumption also lowers the city's heat-tariff compensation.

**How we will measure it** (baselines and targets agreed with the offices during the Use Case Sprint):
- average time per first consultation;
- share of requests that arrive with a complete building profile;
- number of reports produced and of financing applications prepared after using the tool;
- advisor hours freed per month;
- user understanding and satisfaction (short survey after each report);
- coverage of the citywide overview: buildings profiled, by district and building type.

**Responsible by design.**
- **Numbers are never generated by the language model.** They come from expert-approved formulas and a versioned measure catalogue. The model explains them and cites their sources.
- **Provenance on every value:** verified record, user-reported, reference assumption or calculated result, with source and date. Completeness and uncertainty are always shown, and every report is labelled preliminary.
- **Human in the loop:** the report is preparation for a consultation, not a decision. Advisors can review and correct profiles in assisted-use mode.
- **Privacy:** only building data is needed; personal data is minimised and optional. Assisted access needs the user's consent and a role. The citywide overview uses aggregated, anonymised profiles with a minimum group size, and states its coverage.
- **Traceability:** every answer's sources, tool calls and figures are logged through GENIE AI's observability stack, so an advisor can see why the assistant said something.

**Inclusive.** Ukrainian-first interface and plain language; a light web app that works on a phone and on slow connections; reports saved as PDF for use during outages; accessibility to WCAG 2.1 AA; users without bills still get an estimate by building type, clearly flagged as such.

**Open and reusable.** All code is released under Apache 2.0. The measure catalogue uses an open CSV/XLSX format (applicability, cost range, savings assumption, source, date, units, limitations), so other Ukrainian cities can adopt the tool and plug in their own data.

---

## 3. Team Capability (20%)

**Team.** `[Team name]`, 4 members. `[For each member, 1–2 lines: role on this project, relevant experience, one concrete past project. Example structure only:]`

| Member | Role on this project | Relevant experience |
| --- | --- | --- |
| `[Member 1]` | Technical lead: agent, calculation engine, deployment | `[e.g. years in ML/LLM systems, past projects]` |
| `[Member 2]` | Data and retrieval: document ingestion, catalogue, evaluation | `[...]` |
| `[Member 3]` | Energy and buildings domain: measures, standards, calculations | `[...]` |
| `[Member 4]` | Product and UX: questionnaire, report, user testing, city liaison | `[...]` |

**Evidence from the technical assessment.** For the Zindi assessment we built an agent that answers 600 questions over real municipal transport, building-energy and urban-greenery sources in 15 file formats, including spreadsheets, PDFs, GIS layers, LiDAR point clouds and IFC building models. It uses a single open model of 1.7B parameters. The model writes Python that calls our own deterministic readers and calculators, and every answer cites the exact file, sheet and cell or page it came from. The run stayed far inside the limits (at most 5 model calls and 3,953 generated tokens per question, against 15 and 12,000), and every step is logged. This is the same pattern Rivne needs: numbers from approved logic, explanations from a small model, sources always shown.

**Readiness to work with Rivne.** We commit to the full year of the Challenge, including the Use Case Sprint workshops and the pilot. `[Time zone: e.g. "most of us are in UTC+3, one hour ahead of Rivne".]` `[Language: name any Ukrainian speaker; otherwise: "all user-facing text will be reviewed in Ukrainian by the offices and UNDP, and we will budget for professional translation".]` We will co-design the questionnaire, catalogue and report templates with the Energy Efficiency Office and the Office for Decarbonisation, and visit Rivne during the pilot if the city agrees.

---

## 4. Technical Approach (35%)

### Architecture

1. **Front end.** GENIE AI's web app (Vue 3) and mobile app, extended with the guided questionnaire, a scenario-comparison view and report export. Ukrainian interface.
2. **Identity and roles.** GENIE AI's Keycloak: residents, HOA and SME users; advisors (assisted-use mode); city analysts (aggregate view only).
3. **Orchestration.** GENIE AI's ChatQnA orchestrator with an agent graph (LangChain and LangGraph, which GENIE AI incorporates). The agent calls tools rather than inventing answers: profile builder, completeness checker, measure-applicability rules, calculation engine, financing lookup and report generator.
4. **Knowledge base (RAG).** GENIE AI's Dataprep and Docling ingest standards, audits, past project documents, programme rules and the offices' templates. Multilingual embeddings (BAAI/bge-m3, which covers Ukrainian) and a reranker run on TEI; ArangoDB stores vectors and the document graph. Every chunk keeps its source, version and date, and every answer cites them.
5. **Calculation engine (our main new component).** A deterministic Python service. Formulas from the applicable standards and audit methodology are translated into structured calculation tables and approved by the city's experts. A versioned measure catalogue holds applicability conditions, cost ranges and savings assumptions. Outputs are ranges with payback and provenance tags. Audit estimates are kept separate from measured post-implementation results.
6. **Model serving.** vLLM with a small open model, chosen by a Ukrainian-language evaluation (candidates from the Qwen, Gemma and Llama families). It runs on a single T4-class GPU, GENIE AI's entry hardware profile, so the city or UNDP can host it affordably and keep data in-country.
7. **Observability and audit.** GENIE AI's OpenTelemetry pipeline with VictoriaMetrics, VictoriaLogs, VictoriaTraces and Grafana. Every answer's retrieved sources, tool calls and figures are traceable, with personal data redacted from traces.
8. **Reports.** Generated from the offices' own consultation templates as PDF or DOCX.

### How we will use GENIE AI

GENIE AI is the backbone, not an add-on. We deploy its standard stack (Docker Compose for development, its Helm chart for the city's servers) and use its RAG pipeline, model serving, identity, guardrails, observability and front end as they are. Our contribution sits on top as GENIE-compatible services: the questionnaire and report views in its front end, the agent graph and tools in its orchestration layer, and the calculation engine with the measure catalogue as a new service. We will contribute generic improvements back to GENIE AI, for example Ukrainian language support and a "deterministic calculation tool" pattern that other public-sector deployments can reuse.

### Data

We start from the data types in the brief: municipal building records (mostly XLSX or CSV), audits and project documents (PDF, DOCX, spreadsheets), state standards and methodologies, user answers and uploaded bills, the curated measure catalogue, financing programme rules, and consultation templates. Records are imported read-only with the city's permissions. Where coverage is missing, the tool asks the user or uses a reference assumption, and says so. Standards that are not freely available are used only as the city permits.

### Evaluation

- **Accuracy against past cases:** with the offices, we collect 20 or more past consultations or audits and compare the tool's measures and cost ranges with the audit recommendations.
- **Citation and provenance checks:** every figure must trace to a catalogue entry, formula or record.
- **Language quality:** advisors review Ukrainian answers and reports.
- **Usability:** sessions with users matching the three personas.
- **Safety:** tests for overconfident or out-of-scope advice; the assistant must say when it does not know.

We will reuse the test harness from our technical assessment: per-question traces, budget logs and automatic scoring.

### Roadmap

| Phase | When | Output |
| --- | --- | --- |
| Use Case Sprint | Phase 2 (early 2027) | Co-designed questionnaire and report; data inventory; catalogue v0; agreed KPIs and baselines |
| Prototype | Phase 3 (finalist grant) | MVP features in Ukrainian on GENIE AI; evaluation on past cases; advisor review |
| Pilot | Through 31 Dec 2027 | Live use with the two offices, HOAs and SMEs; optional tracks; citywide overview; KPI report |

### Risks and mitigations

- **Gaps in building data:** completeness score, defaults by building type, all flagged in the report.
- **Wrong or overconfident numbers:** expert-approved formulas only, ranges instead of single values, "preliminary" label, advisor review.
- **Model errors:** the model never produces figures; answers must cite a source or say the information is insufficient.
- **Access to standards:** official public sources first; check permitted use with the city.
- **Outages and weak connectivity:** light front end, PDF export, on-premises deployment option.
- **Ukrainian language quality:** model selection by Ukrainian evaluation and review by city staff.

---

## Team information for the portal fields (not part of the narrative text)

| First name | Last name | Email | Portfolio or GitHub link |
| --- | --- | --- | --- |
| `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| `[ ]` | `[ ]` | `[ ]` | `[ ]` |

Before submitting, confirm: one application, one use case, each person on only one team; every member is 18 or older; the team accepts the one-year commitment and the Apache 2.0 release of all code.
