# Simulated audit by AI agents: protocol (written 2026-12-31 before any agent was started)

Purpose: reviewer comment uoJS-W4b asks for the record in use. Six AI agents, each in one auditor
role, receive only this packet (README, rerun.py, drt.py, the public data, the issued record). They
do not see the paper, the authors' results or each other. This is a simulation by AI agents; it is
not a use by human auditors and is reported as a simulation.

Roles: internal model validator; external compliance auditor; regulator's examiner; analyst for an
affected party; vendor's representative; data journalist.

Task for each agent: (1) rerun the record and compare with record_as_issued.csv; (2) contest it at
least twice: once by tolerance, cutoff or seed, once by stating its own population with --weight;
(3) write report.json.

Read-out, fixed here: agents that reproduce every number of the issued record without help; number
of contests run; contests whose verdict differs from the issued record; determinate contested
verdicts and how many agree with held-out records; items each agent says are missing. Counts only;
no result is read by demographic group. Reported whatever the outcome. One run, no reruns of an
agent unless it crashes before writing report.json.
