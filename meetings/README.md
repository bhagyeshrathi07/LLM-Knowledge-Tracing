# Meeting Notes

One file per meeting, named `YYYY-MM-DD-advisor.md` (team + advisor) or `YYYY-MM-DD-team.md` (students only). Use `TEMPLATE.md`.

Expectations: at least one advisor meeting every two weeks and one team-only meeting every week. Notes are written within 24 hours of the meeting by the designated note-taker and reviewed by the other attendees before the next meeting.

Every action item names one owner and one due date. Action items carry forward until closed; closed items are moved to "Accomplished Since Last Meeting" in the following note.

## Index

| Date | Type | Note-taker | Key outcome |
|---|---|---|---|
| 2026-08-31 | Advisor | Ronak Patel | Advisor proposed project ideas; team chose knowledge tracing for LLMs across training checkpoints |
| 2026-09-01 | Advisor (impromptu, in person) | Bhagyesh Rathi | Scope discussed in more detail; advisor to share papers |
| 2026-09-03 | Advisor (e-mail) | All | Abstract feedback: NeurIPS target, add visualization, simplify last paragraph |
| 2026-09-08 | Team | Aniket Sarrin | Advisor feedback reviewed; KT reading divided among members |
| 2026-09-15 | Team | Aniket Sarrin | Paper summaries presented; time step = checkpoint identified as Decision 1; two-phase plan |
| 2026-09-23 | Team | Ronak Patel | Literature search reviewed: core claim holds, abstract claim to soften; data verification plan |
| 2026-09-29 | Team | Bhagyesh Rathi | Data verified; Decisions 1–5 adopted; track owners set; repo, ingest, curves, baselines built |
| 2026-10-19 | Advisor | Ronak Patel | Results presented; advisor interested in baseline ladder (subject vs. item); held-out test-set check suggested; CoT/hallucination KT noted as later direction; BKT next |
| 2026-11-16 | Advisor | Ronak Patel | Rescoring, ablation and held-out transfer results presented; next experiment is all learner models and two baselines (plain and recency-weighted item average) on all six models; horizon 1 is enough for now; conversation-level tool to start on the side |

## Next

- Book the next advisor meeting (target early November) and add its note the same day.
- Record Decision 6 (MMLU only for learner models; other benchmarks kept for the ladder, transfer tests and controls; adopted 2026-10-27, `docs/project-notes.md` §6) in the next meeting note under "Accomplished Since Last Meeting".
