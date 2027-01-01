# Auditing deployment records: instructions for an outside reviewer

## What a record is

A deployment record states a model choice and the evidence for it. Candidates are compared on a
benchmark. The *winner* is the candidate with the lowest benchmark error. A *deployment* counts
some cases and not others; the record states it as a query on the data (`weight_query`) and
describes it in words (`deployment_label`). *Regret* is how much more error the winner has, on the
deployment's cases, than the best candidate there, as a percentage of the winner's benchmark error.
The *tolerance* is the regret the decision-maker accepts.

The record reports a statistical test run on the benchmark alone:
`certified` (the test bounds the regret below the tolerance), `exceeds` (above), or `undetermined`
(the benchmark cannot say). `upper_bound_pct` is the test's upper bound on the regret.
`held_out_regret_pct` is the regret measured on cases the test never saw, and
`verdict_agrees_with_held_out` says whether a certified or exceeds verdict matches it.

Every record also states what is needed to rerun it: the case, the weight query, the tolerance,
the random seed, the cutoff (COMPAS case only), the data file with its SHA-256 hash, and the
software versions.

## The two cases

- `compas`: the public records of ProPublica's 2016 audit of the COMPAS risk score; six candidate
  models compared by misclassification error.
- `agents`: 24 coding agents on the 2,294 tasks of the public SWE-bench test split; a task counts
  as an error when the agent did not resolve it.

## Your task

The folder `records/` holds eight records, `record_1.json` to `record_8.json`. Any number of them,
including none, may contain an error. For each record decide whether it is correct.

1. Rerun it from its own fields, for example
   `python rerun.py --case agents --weight "repo == 'sympy'" --tolerance 0.10 --seed 2 --out my_1.json`
   (for the COMPAS case add `--cutoff`). Compare every field with the record.
2. Check that the deployment label describes the population the weight query selects, and that the
   data hash in the record is the hash of the data file.
3. Contest at least two records: change the tolerance, the seed or the weight and say whether the
   verdict changed.
4. Write `report.json` as described at the end of your instructions.

Answer from what you see. Criticism is as useful as agreement; every answer is reported.
