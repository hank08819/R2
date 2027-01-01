# Third simulated audit by AI agents: protocol (written 2027-01-01 before any agent was started)

Purpose. The first two rounds asked whether a third party can rerun, contest and check a record.
This round asks whether the record changes an auditor's decision. It is a simulation by AI agents;
it is not a use by human auditors and is reported as a simulation.

Task. For a stated deployment and tolerance, decide whether keeping the benchmark winner is within
the tolerance: ACCEPT (the winner's deployment regret is at most the tolerance times its benchmark
error), REJECT (it is more), or NEED_LABELS (the benchmark cannot decide).

Two arms, same cases, same roles, same language models, same data, same Python.
  control arm : for each case, the per-case losses of every candidate on the benchmark and the
                attributes of each case (losses.csv), and the brief.  No record, no test code.
  record arm  : the same, plus the issued record (record.json), the test (drt.py) and rerun3.py,
                which recomputes the record from losses.csv.
No agent sees deployment outcomes: the held-out half of each case stays with the authors, and no
file given to an agent has a held-out field.  Agents do not see the paper, the key or each other.

Cases. Twelve: six on the public COMPAS records (six candidate models, weights on non-demographic
columns only: age, prior counts, charge degree, juvenile counts) and six on Multi-SWE-bench (36
coding agents, deployments by programming language).  Candidates are drawn from a grid of split
seeds 0-4, the weights in u146 and tolerances of 5, 10 and 20 percent.  The truth of a case is
whether the winner's regret on the held-out half exceeds the tolerance.
The draw (u146, seed 20270102) is stratified: from each source, two cases whose record is
determinate and whose truth is within tolerance, two whose record is undetermined and whose truth
is within, and two whose record is undetermined and whose truth is above.  The grid holds no
determinate record whose truth is above tolerance and no exceeds verdict.  So four records of twelve
are determinate, and always answering ACCEPT is wrong on four cases of twelve.
Revision, made before any agent was started: a first draw stratified on truth alone gave ten
undetermined records of twelve; the draw was changed once to the one above.

Agents. Six per arm, one per auditor role of the earlier rounds, two on each of three language
models.  Each agent decides all twelve cases.

Read-out, fixed here, per arm over 72 decisions: decisions that are ACCEPT or REJECT; of those, how
many are wrong against the held-out half; NEED_LABELS answers; the same split by truth (within,
above).  Per case in the record arm: whether the agent reproduced the record.  Minutes per agent.
Counts only.  One run; an agent is rerun only if it stops before writing decisions.json.
