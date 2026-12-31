# Rerunning an audit record: instructions for an outside reviewer

Thank you for helping. This takes about 30 to 45 minutes. You do not need to know the method.

## What you are checking

A deployment record states four things about a model choice: the weight (which cases the
deployment counts most), the tolerance (how much extra error is acceptable), the verdict of a
statistical test, and the check on held-out records. The claim under test is that someone outside
the team can rerun the record from public data, get the same numbers, and contest it by changing
the weight or the tolerance.

The data are the public records of ProPublica's 2016 audit of the COMPAS risk score
(`data/compas-scores-two-years.csv`, from github.com/propublica/compas-analysis; 6,172 defendants
under ProPublica's own filter). Six candidate models are compared by misclassification error. The
benchmark counts every defendant once. Four other weights are stated in the script (W1 to W4).

## Steps

1. Install: `pip install numpy pandas scikit-learn`
2. Rerun the record as issued: `python rerun.py`
3. Compare your `my_record.csv` with `record_as_issued.csv`. Note any number that differs.
4. Contest it. Change one thing and rerun, for example
   `python rerun.py --tolerance 0.10`, `python rerun.py --cutoff 7`, `python rerun.py --seed 3`,
   or state your own population: `python rerun.py --weight "age < 25" --out contest1.csv`
   (any pandas query on the columns of the data file).
   Say whether the verdict changed and whether you could tell why.
5. Fill in `FEEDBACK_FORM.md` and return it with your `my_record.csv`.

## Reading the output

- **verdict**: `certified` means the test bounds the winner's extra error under that weight below
  the tolerance; `exceeds` means it is above; `undetermined` means the benchmark cannot say.
- **upper_bound_pct**: the test's upper bound on that extra error, in percent of the winner's
  benchmark error.
- **held_out_regret_pct**: the same quantity measured on records the test never saw.
- **verdict_agrees_with_held_out**: `yes` or `NO` for certified and exceeds; blank for undetermined.

Please answer from what you see. Criticism is as useful as agreement; every answer is reported.
