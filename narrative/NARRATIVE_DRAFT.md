# Narrative Proposal: Draft skeleton (Rivne Energy Advisory AI Assistant)

> Before writing, open the funding portal preview link and paste the real questions here.
> The sections below follow the **panel scoring criteria** in the official rules.

## Use Case Alignment (20%)
- Problem in Rivne: wartime outages and high energy costs. The Energy Efficiency Office and the Office for
  Decarbonisation are overloaded with the same first-stage questions. The pre-project delay means fewer financing applications.
- Personas: Olena (city advisor), Andriy (homeowner-association chair, Energy Efficiency Fund application), Iryna (bakery, generator vs PV and battery).
- How each MVP feature maps to a pain point: guided profile, measure comparison, indicative cost/effect/payback, exportable report.

## Impact Potential (25%)
- KPIs to propose: time per first consultation, number of prepared applications, data completeness of incoming requests,
  how many advisor hours are freed up, and the citywide anonymised demand map.
- Responsible design: a clear "preliminary, not an energy audit" label. The tool tags every value as *verified record / user-reported /
  reference assumption / calculated*. Numbers come from deterministic, expert-approved calculation tables and never from the LLM.
- Inclusive: Ukrainian-first UI, low bandwidth, works during outages (offline-capable / small model), accessibility.
- Open source: MIT/Apache code, plus an open catalogue of measures and their sources.

## Team Capability (20%)
- 4 members: roles, relevant experience (data science, ML/LLM systems, energy/buildings, UX/product).
- Readiness to collaborate with Rivne's offices: language, time zone, availability for a 1-year commitment.
- Evidence: our Zindi technical assessment result (cited RAG over municipal sources with a ≤3B model).

## Technical Approach (35%)
- Architecture: questionnaire → building profile → rule-based measure applicability → deterministic cost and savings
  engine (DBN/DSTU-based tables, audit reference cases) → small open LLM (≤3B, self-hostable) for explanations
  with citations → PDF report.
- RAG over standards, audits and financing programme rules, with source dates, uncertainty and a completeness score.
- **GENIE AI**: how we use it (REQUIRED; check the IEEE info slides and FAQ for what GENIE AI is and how it is accessed).
- Data governance: municipal records access, personal data minimisation, assisted-use permissions.
- Evaluation plan: advisor-reviewed test cases and a comparison against past audits.
- Roadmap: Phase 2 sprint → Phase 3 prototype ($10k) → pilot.

## Open questions for the team
- What exactly is GENIE AI? Read: https://ieeeht.org/wp-content/uploads/2026/11/FAQ-_-GenAI-for-Good-Challenge_-Cities-Edition-1.pdf
  and https://ieeeht.org/wp-content/uploads/2026/11/GAI4GC-Informational-Video-Slides.pdf
- Do we have a Ukrainian speaker, or an energy/building engineer on the team?
