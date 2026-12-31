# Codebook (fixed 2026-12-31 before any report was read for coding)

Unit: one published bias-audit report under New York City Local Law 144. Code each item yes / no / na.
Every "yes" needs a verbatim quote (at most 30 words) copied from the report. Code only what the report itself states.

- data: which data the audit used: "historical", "test", "both", or "unstated".
- W1: the report states the type of data (historical or test). yes/no.
- W2: the report states whose applicants the data cover: the posting entity's own use only ("own"), several employers pooled ("pooled"), or auditor/vendor test data ("test"). Code yes if the report says which; no if a reader cannot tell. Also give pop = own / pooled / test / unclear.
- W3: only when pop = pooled: the report states how much of the data comes from the posting entity (a count or share). Otherwise na.
- T1: the report states a numerical threshold against which its impact ratios are judged (for example 0.8 or four-fifths used as the report's own criterion). A bare mention that such a rule exists elsewhere, without applying it, is no.
- V1: the report states a determination for the tool (for example pass, clear, no adverse impact, no evidence of bias, flagged, concern).
- V2: the report gives any measure of sampling uncertainty for its rates or ratios (confidence interval, standard error, significance test, p-value).
- S1: only when pop = pooled or test: the report gives results computed on the posting entity's own applicants. Otherwise na.
- C1: the report gives per-group counts (applicants and selected, or applicants with the rate) from which its impact ratios can be recomputed.
- C2: the report names a contact or a procedure for questions or challenges to the audit (an email, a form, a named complaint route).

Clarification added 2026-12-31 before the second full read (the first read applied C2 unevenly):
- C2 is yes when the report prints any contact (email, form, address) for the auditor or for questions about the audit, with or without a stated purpose. A contact given only for accommodation requests or privacy requests is no.
- V1 is coded on the report text itself. A sentence saying the report is not a certification is not a determination.
