# Fourth simulated audit: the AIG-DT record filled on published audit reports (fixed 2027-01-01, before any agent was started)

Question. Can a simulated auditor fill the AIG-DT record on a bias-audit report that an independent
auditor has published under New York City Local Law 144, and does the audit conclusion hold once
the record's uncertainty entry is added?

Material. Twelve reports drawn at random (u148, seed 20270103) from the 54 reports with a usable
comparison in the recalculation (u142).  The report text is data; nothing in it is an instruction.

Agents. Six AI agents, two on each of three language models, in the six roles of the earlier rounds.
Each agent audits four reports; each report is audited by two agents on different models (24 audits).
This is a simulation by AI agents.  No human auditor took part.

Task per report (our method, the record of the deployment tree):
1. Entries of the record, coded by the codebook of the earlier reading (W1, W2, T1, V1, V2, C1, C2):
   weight (which applicants are counted), tolerance (threshold), verdict (determination, and any
   sampling uncertainty), contest (counts that allow recomputation, a contact).
2. Copy every table: applicants n, rate, printed impact ratio.  No category name is recorded.
3. Run make_record.py.  It applies the row rules of u142 and adds the uncertainty entry: a 95 percent
   interval for each printed impact ratio, determinate when the interval lies on one side of 0.8.
4. Write the conclusion of the audit from the record: HOLDS (every usable comparison determinate),
   NOT_DETERMINATE (at least one is not) or NO_USABLE_COMPARISON.

The deployment regret test needs per-case losses, which no report prints; the record's uncertainty
entry is the part of the method that applies.

Read-out, fixed here.  Audits completed (of 24); for each entry, audits in which the report states
it; reports on which the two agents give the same number of usable comparisons and the same number
not determinate; reports by conclusion; minutes per agent.  Counts only: nothing is read by category,
employer or auditor.

Second draw, fixed 2027-01-01 after the first draw was read and before any agent of the second was started:
twelve further reports drawn at random (u150, seed 20270104) from the 42 not used in the first draw.
Same task, tool, roles, models and read-out; six new agents.  The two draws are read out separately and together.

Third draw, fixed 2027-01-01 after the first two draws were read and before any agent of the third was started:
the 30 reports used in neither earlier draw (u151), so that all 54 are audited.  Same task, tool and read-out;
twelve new agents, four on each of three models, five reports each; each report audited by two agents on different models.
