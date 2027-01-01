# Simulated audit on premarket summaries of AI-enabled medical devices (fixed 2027-01-01, before any summary of the sample was read)

Material.  The FDA list of AI-enabled medical devices (file ai_enabled_devices_list.csv, downloaded 2027-01-01,
1,709 devices).  Frame: the 1,647 entries cleared under 510(k) (submission number starting with K).  Each has a public
510(k) summary written by the manufacturer and posted by the agency.  These are premarket summaries, not independent audits.
Draw (u152, seed 20270106): the K-numbers are put in random order; summaries are downloaded in that order from the
agency's standard address until 36 are readable.  Readable: the file is a PDF and pdftotext gives at least 5,000
characters.  Anything else (no file, scanned pages) is skipped and counted.  The next 3 readable summaries after the 36
are the pilot: used to test the task and the tool, then excluded.
Batches, fixed here: three batches of 12 (the 36 in draw order).  Per batch six AI agents, two on each of three language
models, four summaries each; every summary is audited by two agents on different models (72 audits, 18 agents).
This is a simulation by AI agents.  No human auditor took part.

Task per summary (the record of the deployment tree):
1. Entries, each yes or no, coded on the summary text only:
   P1 weight: the summary states which cases the performance test used and how many.
   A1 tolerance: it states a numerical acceptance criterion or performance goal for a performance measure.
   D1 verdict: it states that the performance test met its acceptance criteria, goals or requirements (a statement
      of non-inferiority to a stated comparator counts).
   U1 uncertainty: it prints an interval or another measure of sampling uncertainty for a performance measure.
   C1 contest: it prints the number of cases behind at least one reported proportion.
2. Endpoints: every proportion the summary reports for the device's standalone performance (sensitivity, specificity,
   accuracy, positive or negative agreement) together with the number of cases n it is computed on.  Per endpoint:
   n, the proportion, the acceptance criterion for that endpoint if one is printed (else null), and the printed
   interval if any.  No company, device, reader or subgroup name is recorded.
   Standalone performance is the device's output against a reference standard; reader studies and ratings of
   acceptability by experts are left out.  n is the denominator of that proportion (cases, not a total of the
   data set); where the summary prints the proportion without its denominator, the endpoint is still listed, with n null.
3. make_record5.py adds the uncertainty entry: a 95 percent Wilson interval from n and the proportion.  An endpoint is
   usable when n is at least 10, n appears in the text and the proportion is in [0,1].  With a criterion, the endpoint
   is determinate when the interval lies on one side of it.
4. Conclusion from the record: ALL_DETERMINATE (at least one endpoint has a criterion and every such endpoint is
   determinate), NOT_DETERMINATE (at least one is not), NO_CRITERION (usable endpoints, none with a criterion),
   NO_USABLE_ENDPOINT.

Clarifications after the pilot (three summaries outside the sample, one agent), made before any summary of the sample
was read: the wording of D1, of standalone performance and of n above; the record now counts the endpoints reported
without a denominator and how many of them print an interval.

Agreement rule, fixed here.  Two agents agree on the endpoints of a summary when their usable endpoint lists are
identical as sets of (n, proportion to three decimals, criterion).  Agreement on the conclusion and on each entry is
counted separately.

Read-out, fixed here.  Summaries tried, skipped, audited; audits completed; per entry, audits coded yes; summaries
with identical endpoint lists; summaries with the same conclusion; entry pairs in agreement; summaries by conclusion
(where the two agents agree); usable endpoints, those with a criterion, those not determinate, and endpoints
reported without a denominator (first agent);
minutes per agent.  Each batch and the total.  Counts only.
