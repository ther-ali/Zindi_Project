# Phase 1 submission checklist (team IraqYP)

**Deadline: 13 Dec 2026, 23:59 EST** (07:59 on 14 Dec in UTC+3). Both parts are required; late or incomplete applications are not considered.

## Where we stand (12 Dec 2026)

- **Zindi:** ranked 242 with a best public score of 0.1436 (uploaded 11 days ago). 3 of 22 submissions used. The new final file is ready but not uploaded yet.
- **Top-100 cutoff:** about 0.78 on the public leaderboard (#1 is 0.985). Only the top 100 get their narrative reviewed by the panel.
- **Zindi team:** 3 members have joined; Shukri's invite is still pending.
- **Code:** published under Apache 2.0 at https://github.com/ther-ali/Zindi_Project
- **Narrative:** full draft ready; member details and experience still to fill in.

## A. Zindi technical assessment (zindi.world/competitions/GenAI-for-Good-Challenge)

- [ ] **Upload the final file today:** `1_Zindi_submission/submission.md` (249 KB). Limits: 1 submission a day, counted for the whole team. Then check the Submissions tab shows a score, not an error.
- [ ] **Shukri accepts the team invite** (Team tab). New members may be blocked in the final days.
- [ ] **Select 2 final submissions** before the close: the two best public scores. If none are selected, Zindi uses the best public score.
- [x] Code ready to hand over if we are verified: GitHub repository and `4_Code`.

## B. Narrative proposal (IEEE Funding Portal: grantinterface.com, urlkey `ieeecorporate`)

- [ ] Each member sends: **first and last name, email, portfolio or GitHub link**, and 2 lines on real experience and role.
- [ ] Fill the `[bracketed]` items in the narrative draft: roles, experience, time zone, Ukrainian language.
- [ ] One member signs in, opens the GenAI for Good application and clicks **Preview** to see the questions and length limits.
- [ ] Paste each section into the questions of the same criterion (Use Case Alignment 20%, Impact Potential 25%, Team Capability 20%, Technical Approach 35%) and trim to the limits.
- [ ] Enter every member's details in the portal's team fields (not in the narrative answers). Use case: **Rivne, Ukraine: Energy Advisory AI Assistant**.
- [ ] Submit, and save the confirmation in the team folder.

## C. Open source

- [x] Apache 2.0 `LICENSE` and `NOTICE` in the code.
- [x] Code published publicly: https://github.com/ther-ali/Zindi_Project
- Note: `ifcopenshell` (used only for IFC files) is LGPL-3.0; it is installed separately, not bundled. The GENIE AI solution in the narrative must use permissive licences only.

## Quick facts for the forms

| Item | Value |
| --- | --- |
| Team | IraqYP (Zindi) |
| Model | Qwen/Qwen3-1.7B (Apache 2.0), fast mode, seed 42 |
| Code version | d5c96b8f |
| Test questions answered | 600 of 600; format check passed |
| Budget used | at most 5 calls and 3,953 generated tokens per question (limits 15 and 12,000) |
| Code ran cleanly | 383 of 600 (64%) |
| Compute | Google Colab T4, about 5.7 GPU hours in 4 quarters |
