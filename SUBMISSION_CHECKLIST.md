# Phase 1 submission checklist

**Deadline: 13 Dec 2026, 23:59 EST** (07:59 on 14 Dec in UTC+3). Both parts are required; late or incomplete applications are not considered.

## A. Zindi technical assessment (zindi.world/competitions/GenAI-for-Good-Challenge)

- [ ] **Upload the final file:** `1_Zindi_submission/submission.md` (in the repo: `outputs/final_d5c96b8f/submission.md`). Limits: 1 submission a day, 20 in total, counted for the whole team.
- [ ] **Check the score** appears on the leaderboard. Only the top 100 go on to the panel review of the narrative.
- [ ] **Select 2 final submissions** before the close. If we upload only one, select that one.
- [ ] **Team on Zindi:** every member is in our Zindi team. New members cannot join in the final 5 days.
- [ ] **Keep the code ready to hand over:** top teams must provide runnable code on request (`4_Code`).

## B. Narrative proposal (IEEE Funding Portal: grantinterface.com, urlkey `ieeecorporate`)

- [ ] One member signs in, opens the GenAI for Good Challenge application and clicks **Preview** to see the questions and length limits.
- [ ] Fill the `[bracketed]` items in `2_Narrative_proposal`: team name, each member's role and real experience, time zone, language.
- [ ] Paste each section into the portal questions of the same criterion: Use Case Alignment 20%, Impact Potential 25%, Team Capability 20%, Technical Approach 35%. Trim to the limits.
- [ ] Enter **every member's first name, last name and email**, and a **portfolio or GitHub link**, in the portal's team fields (not in the narrative answers).
- [ ] Use case: **Rivne, Ukraine: Energy Advisory AI Assistant**. One application per team; each person on one team only.
- [ ] Submit, and save the confirmation email or a screenshot in this folder.

## C. Open source

- [x] Apache 2.0 `LICENSE` and `NOTICE` added to the code (`4_Code`). The pyproject and README now say Apache 2.0.
- [ ] Publish the code publicly (for example a team GitHub repository). The Official Rules say all code produced during the Challenge will be publicly released under Apache 2.0.
- Note: `ifcopenshell` (used only for IFC files) is LGPL-3.0. It is installed separately, not bundled, and the FAQ says the Zindi assessment does not need open-source licensing; the GENIE AI solution in the narrative must use permissive licences only.

## Quick facts for the forms

| Item | Value |
| --- | --- |
| Model | Qwen/Qwen3-1.7B (Apache 2.0), fast mode, seed 42 |
| Code version | d5c96b8f |
| Test questions answered | 600 of 600; format check passed |
| Budget used | at most 5 calls and 3,953 generated tokens per question (limits 15 and 12,000) |
| Code ran cleanly | 383 of 600 (64%) |
| Compute | Google Colab T4, about 5.7 GPU hours in 4 quarters |
