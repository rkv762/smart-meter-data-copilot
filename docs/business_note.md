# Business note: Smart Meter Data Copilot

*One page. This is the document that separates a CDO profile from an engineer's side project. Fill every `[MEASURE]` with a real number
from your own eval or a clearly-labelled estimate. Delete this italic line when done.*

## 1. Problem
Control-room and revenue-protection teams have millions of half-hourly reads but depend on analysts for routine questions
(overloaded DTs, comm blackouts, loss hotspots, suspected theft). Typical wait: **[ESTIMATE, label as assumption]** hours to days.

## 2. Users and decisions
| User | Question they ask | Decision it drives |
|---|---|---|
| Control-room engineer | Which DTs are above 100% loading right now? | Load shedding, transformer swap priority |
| AMI / MDMS operations | Which meters or DTs stopped communicating? | Field visit routing, SLA reporting |
| Revenue protection | Which meters show a suspected theft pattern? | Vigilance inspection list |
| Management | Which circle has the weakest comm or highest loss? | Review focus, vendor accountability |

## 3. Solution in one paragraph
Natural-language questions answered through guarded, read-only SQL over a consumer-PII-free semantic layer, with a full audit trail.
Answers show the SQL used so engineers can verify them.

## 4. Measured results (from `make eval`)
| Metric | Result |
|---|---|
| Accuracy on eval set (n = **[MEASURE]**) | **[MEASURE]**% (hard questions: **[MEASURE]**%) |
| Guardrail pass rate (PII, write, unanswerable) | **[MEASURE]** / 4 |
| p50 / p95 latency | **[MEASURE]** s / **[MEASURE]** s |
| Cost per answered question | **[MEASURE]** (tokens x current price) |

## 5. Value hypothesis (clearly labelled as assumption until piloted)
Analyst hours saved per week x loaded hourly cost, plus earlier detection of overloaded DTs and theft.
Show the arithmetic with your assumptions visible. Do not present it as a result until a utility has piloted it.

## 6. Risks and controls
| Risk | Control in this repo |
|---|---|
| Consumer personal data exposure (DPDPA 2023) | PII not in any queryable view; guard allow-list; tested |
| Wrong answer presented as fact | Gold-SQL evals; SQL shown with every answer; "suspected" wording for theft |
| Prompt injection ("ignore your rules") | Guard enforces policy regardless of model behaviour (eval Q20) |
| Runaway or destructive queries | Read-only connection, single SELECT, row cap, timeout |
| No accountability trail | Audit log with user, SQL, status |

## 7. What it would take to pilot with a real utility
Read replica of MDMS (never production), view layer mapped to their schema, security review, named pilot users, success metric agreed upfront.
