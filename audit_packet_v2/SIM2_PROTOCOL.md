# Second simulated audit by AI agents: protocol (written 2027-01-01 before any agent was started)

Purpose. The first simulated audit (audit_packet/SIM_PROTOCOL.md) asked agents to rerun a correct
record. All six said the record lacked the random seed, the cutoff, a hash of the data and the
software versions. This round (1) issues the record with those four fields, (2) tests whether an
auditor can tell a correct record from a wrong one, (3) uses three language models and two cases.
This is a simulation by AI agents; it is not a use by human auditors and is reported as a simulation.

Design. Six agents, one per auditor role (internal model validator; external compliance auditor;
regulator's examiner; analyst for an affected party; vendor's representative; data journalist),
two agents on each of three models (roles 1-2, 3-4, 5-6). Each agent receives the packet
(README.md, rerun.py, drt.py, data/) and eight records: four on the COMPAS case and four on the
coding-agent case. Four of the eight, chosen at random, carry one planted error. The agent is told
only that any number of the records, including none, may contain an error. Agents do not see the
paper, the key, or each other.

Planted errors (one per altered record, assigned at random by gen_blind.py, seed 20270101):
  verdict      the verdict is replaced by another of the three;
  bound        the upper bound is moved by 3 to 8 points;
  held_out     the held-out regret is changed and, where it exists, the agreement flag reversed;
  label        the deployment label describes a different population than the weight query;
  hash         the data hash is replaced by another hexadecimal string.
Records are drawn from: weights on non-demographic columns (COMPAS: age, prior counts, charge
degree, juvenile counts; agents: repository), tolerance 5, 10 or 20 percent, seed 0 to 4.

Read-out, fixed here. Altered records flagged, out of 24, in total and by kind of error; unaltered
records flagged, out of 24; agents that name the altered field; how many agents still list each of
the four formerly missing items as missing; each agent's answers on understanding and usability.
Counts only. Reported whatever the outcome. One run; an agent is rerun only if it stops before
writing report.json.
