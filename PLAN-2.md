# Follow-up plan: does AI adoption precede more high-impact output?

Status: design only. No outcome by field and country has been looked at. Seen so far: the published study (national totals to 2023), and exposure-side counts (world AI papers by field; national counts of AI, computer-science and all papers for 2002-2011; two feasibility calls on computer science, which is excluded from the analysis).

## Verdict on the candidate design
Country x field x year with country-year and field-year effects is a real improvement: national shocks, world trends and coverage changes common to a field all drop out. Regressing output on the cell's own AI share is still not credible:

* **Mechanical link.** AI papers sit in both the share and the output. In simulation with zero true effect, the slope was +0.011 per point of AI share when AI papers are simply extra, and -0.028 when only non-AI papers fluctuate. The sign depends on the accident, not on AI.
* **Counting only non-AI papers does not fix it.** Authors who switch to AI leave the count, so it is biased down.
* **Endogenous adoption.** Growing, well-funded groups adopt first. Lags do not remove this. Leads can reveal it but not repair it.

## Better design: predetermined exposure, long differences
For country c and field f (OpenAlex's 26 fields minus Computer Science):

`change in ln Y[c,f] = country_c + field_f + theta * s_c * a_f + gamma * o_c * a_f + error`

* `Y`: top-10%-cited articles and reviews, **AI and non-AI together**, 2007-2011 to 2018-2022. The total does not move when a paper is relabelled as AI **within its field**; it does move if the paper's primary topic shifts into Computer Science, which is excluded (corrected by Amendment 2).
* `s_c`: log share of AI topics (subfield 1702) in the country's papers, 2002-2006, standardised. Fixed before deep learning.
* `a_f`: rise in the field's world share of AI-method papers between the two periods, **leaving out country c**, standardised. AI method = title or abstract contains "machine learning", "deep learning", "neural network(s)", "random forest" or "support vector machine".
* `o_c`: the same as `s_c` for the rest of computer science. It is essential: it correlates 0.80 with AI specialisation.
* Sample: the 60 countries with the most papers and at least 20 AI papers in 2002-2006; cells with at least 20 top-10% papers in 2007-2011. A later count of 0 enters as 0.5. Unweighted.

`theta` is the extra log growth of output for one SD more early AI strength in a field with one SD more AI uptake.

## What it can and cannot show
**Can:** whether countries with early AI strength gained more in the fields where AI spread most, relative to their other fields and to other countries.

**Cannot:**
* Prove causation. If something else after 2011 favoured the same countries in the same fields (data infrastructure, industrial policy), it looks identical and no pre-period test can see it.
* Measure the world effect of AI, or whether AI reverses a slowdown. Field effects absorb anything shared by all countries.
* Measure productivity. Researchers by country and field are not observed, so more output may mean more people moved in.
* Estimate alpha, beta, delta, or value an AI agent. LLM-era effects are outside the window.
* **Change in the burden-of-knowledge slope: not claimed.** K was already unidentified nationally. The only honest version is exploratory: does `theta` differ by the field's mean team size in 2002-2006? There are only 25 fields and low power.

## Primary metric and intervals
`theta`, with standard errors clustered by country. The 95% interval inverts a studentised permutation test that reassigns across countries the part of `s_c` not explained by `o_c` (9,999 draws); this keeps any dependence between fields. The same p value is used for the test. Smallest effect of interest: **0.04** (about 4% more top-10% papers).

## Gates and placebos, in this order
1. **First stage.** `s_c * a_f` must predict the cell's own rise in AI share: clustered F >= 10. Otherwise stop: exposure is not adoption.
2. **Label audit.** 100 random AI-labelled and 100 unlabelled titles and abstracts, judged blind to country. Precision must be >= 80%; otherwise revise the term list once, before outcomes.
3. **Pre-period placebo.** Same regression on 2002-2006 to 2007-2011. Pass: interval includes 0 **and** lies within +/-0.04. Its residuals also give the real noise and the achievable power, recorded before the main outcome is opened.
4. **False exposure.** Replace `a_f` with the rise of a non-AI method ("CRISPR" or "next generation sequencing"); expected 0.
5. **Main outcome**, opened only after 1-4 are committed.

## Decision rules
| Result | Statement |
|---|---|
| Gates 1 and 3 pass, interval above 0 | Early AI strength preceded higher output growth in AI-using fields (association) |
| Gates pass, interval within +/-0.04 | No effect of the size of interest |
| Gates pass, anything else | Inconclusive |
| Gate 1 fails | Study stops; adoption not explained |
| Gate 3 fails | Pre-existing trend; no claim about AI, whatever theta is |

Gate 4 is reported alongside. If its interval excludes 0, "AI" in the first row becomes "new methods in general".

The companion outcome, non-AI top-10% papers, only helps interpretation. Total up and non-AI not down: added output. Total flat and non-AI down: reallocation. It cannot overturn the primary result.

**Secondary (Holm-corrected):** all papers; top-10% share of papers (impact per paper); top-1% papers.
**Sensitivity:** 2018-2019 only (before COVID); without Medicine and Immunology; without China and the USA; without Engineering and Mathematics; keyword-based AI labels; base size measured in 2002-2006 (mean reversion); drop one field at a time. An annual event-study plot is descriptive.

## Simulation (`sim_design.py`, output in `sim_output.txt`)
Real exposures, synthetic outcomes, 400 replicates a row, fat-tailed noise. The exposures approximate the plan's: specialisation from 2002-2011, "machine learning" only, no leave-one-out.

| Noise (SD of cell log change) | True theta | Mean estimate | Coverage | Rejects at 5% |
|---|---|---|---|---|
| 0.20 | 0 / 0.04 | 0.000 / 0.040 | 93% / 97% | 6% / 98% |
| 0.35 | 0 / 0.04 | 0.000 / 0.041 | 93% / 91% | 5% / 74% |
| 0.35 + country shocks 0.05 along a_f | 0 / 0.04 | 0.001 / 0.040 | 95% / 93% | 3% / 55% |
| 0.35 + country shocks 0.10 along a_f | 0 / 0.04 | 0.001 / 0.040 | 91% / 91% | 7% / 33% |

* The design recovers the known effect without bias, including when general computer-science strength has its own trend (0.040).
* **Power is the weak point:** good if noise is low, poor if countries have their own shocks in AI-heavy fields. Gate 3 tells us which before the outcome is opened.
* Simple clustered intervals cover 91-97%, hence the permutation interval in the plan. Its coverage is still to be simulated.
* The first version permuted `s_c` itself and rejected a true null 22-24% of the time. That is why only the unexplained part is permuted.

## Cost
Checked on 2026-12-29, without a key: $0.10 a day shared by everyone on the same network address, reset daily. A filtered or grouped call costs $0.0001 and a text search $0.001. One call can group by country **and** year (tested on 2 years, 169 countries). It cannot combine field with year, so one call per field.

| Calls | Number | Cost |
|---|---|---|
| All / top-10% / top-1% papers, country x year, 26 fields | 78 | $0.008 |
| AI-method papers, all and top-10%, 26 fields | 52 | $0.052 |
| False exposure, field x period | 2 to 4 | $0.004 |
| Keyword labels, team size, specialisation, audit samples | about 65 | $0.010 |
| **Total** | **about 200** | **about $0.074** |

This fits one fresh day, with little room: extra result pages would push it to two. No key, no email, generic user agent, sequential, cached, stops at $0.01 left.
Time: about 5 minutes to fetch, under 2 minutes to analyse. Memory: under 300 MB in one process (estimate; the panel is about 100,000 rows). Only 0.6 GB was free at the time of writing, so no worker pool.

## Order of work
1. Commit this plan. 2. Fetch exposures, audit labels, first stage. 3. Fetch outcomes, but compute only the pre-period placebo; commit. 4. Open the main outcome. 5. Report whatever the table says.

---

## Fixed before any data for this follow-up were fetched
Added with approval of the plan; no field-level outcome has been seen.

**Added gate (power).** After the pre-period placebo, power to detect theta = 0.04 is computed from its residuals: country rows get random signs (this keeps all dependence within a country, including along the exposure), 0.04 x exposure is added, and the planned test is applied. The main window is 11 years apart, the placebo window 5, so power is also computed with residuals scaled by sqrt(11/5). If **either** is below 80%, the main outcome is still opened, but the report leads with power and "no effect" may be said only if the interval itself lies within +/-0.04.

**Interval coverage.** Simulated with the real exposures and sample, 1,000 replicates and 999 permutations per scenario, before any outcome is computed. Accepted if at least 93% with cell noise alone and with country shocks of 0.05, and at least 92% with shocks of 0.10. If not, the studentisation switches to leave-one-country-out errors and the check is repeated, before outcomes.

**Details the plan left open**
* AI search: `"machine learning" OR "deep learning" OR "neural network" OR "neural networks" OR "random forest" OR "support vector machine"` in title and abstract. False exposure: `CRISPR OR "next generation sequencing"`, world shares without leave-one-out.
* Leave-one-out share of field f for country c: (world AI papers - AI papers involving c) / (world papers - papers involving c).
* The 60 countries are ranked by papers in 2002-2006.
* The placebo uses the same exposures and the cell rule "at least 20 top-10% papers in 2002-2006".
* Permuted exposures are residualised on country effects, field effects and the control, like the real one.
* Gate 4 needs an outcome. It is run on the pre-period change before opening, and on the main change together with the main result. The second is the test that matters.
* Audit question: does the paper develop, apply or evaluate a machine-learning method? Judged by the AI assistant from title and abstract, without authors, countries or citations.
* **Sequestration:** top-10% counts are fetched for 2002-2011 only at first. Counts for 2018-2022, and for top-1% papers, are not downloaded until gates 1-4 are committed. The first stage needs total papers by cell for 2018-2022 as a denominator; only the AI share is computed from them until then.
* Holm correction over the three secondary outcomes. Sensitivity runs are reported without tests of their own.

## Amendment 1, 2026-12-30 14:20 KST: gate 3 has three outcomes

Requested after a fresh review, before the gates were run. It replaces the row "Gate 3 fails" in the decision table.

| Pre-period interval | Reading |
|---|---|
| Includes 0 and lies within +/-0.04 | Pass |
| Excludes 0 | Pre-existing trend; no claim about AI |
| Includes 0 but extends beyond +/-0.04 | Pre-trend not ruled out; this is not evidence of a trend; no claim about AI |

Why: a wide interval can fail the gate from noise alone, and the old wording called every failure a trend. The condition for passing is unchanged and both other outcomes still forbid a claim about AI, so the test is not loosened.

**What had been seen:** no gate estimate had been viewed by anyone when this was written. A rehearsal of the script on 2026-12-30 (about 00:07 KST) did compute gate estimates, from real early-period data for 18 fields and stand-in data for 7; they were written to a temporary file outside the repository and not shown. The main outcome had not been downloaded.

## Amendment 2, 2026-12-30 15:03 KST: papers that leave a field, and a narrower positive statement

Requested after a fresh review. No gate estimate had been viewed and the main outcome had not been downloaded when this was written.

**1. Correction.** The plan said the total does not move when a paper is merely relabelled as AI. That is false if using an AI method moves a paper's primary topic into Computer Science, which this study excludes. Papers matching the AI terms, recounted from the cached world files (total = sum over fields):

| Years | All fields | Filed under Computer Science | Share |
|---|---|---|---|
| 2002-2006 | 45,467 | 15,212 | 33.5% |
| 2007-2011 | 79,084 | 24,320 | 30.8% |
| 2018-2022 | 487,311 | 169,731 | 34.8% |

Many of these are genuine computer science, so the size of the leak is unknown. If applied papers do leak out, theta is probably biased downward, and a null could be an artefact.

**2. One added sensitivity check, without a verdict of its own.** Top-10% papers are assigned to a field if ANY of their topics is in it (`topics.field.id`), for 2007-2011 and 2018-2022, with the same cells and exposures as the primary analysis. A paper can count in several fields. "Disagrees" is fixed now: for a null, the any-topic interval does not lie within +/-0.04. Then, or if the check was not done, "no effect" is not claimed. It is fetched only after gates 1-4 are committed and the primary outcome is complete.

**3. Positive statement.** "Higher output growth" becomes "more top-10%-cited papers", because AI papers may simply attract more citations. All papers and non-AI top-10% papers are reported beside it.

**4. Download order.** The 25 primary files (top-10%, 2018-2022) come first.


## Execution log and deviations, 2026-12-30

**Result:** gate 1 failed (theta = -0.229 points of AI share [-0.472, 0.009], F = 4.1, needed 10 with a positive sign), so the study stopped. The main outcome, the companion, secondary and sensitivity outcomes and the any-topic check were never downloaded. Recomputing gate 1 from the raw files with separate code gave the same estimate and F.

The commits below are in a private working repository, so the public history cannot confirm their order. The plan was not registered with an outside body.

| Commit | Time (KST) | Contents |
|---|---|---|
| 8c649e1 | Dec 29 23:56 | Plan, before any data for this follow-up were fetched |
| a0d414a | Dec 30 00:06 | All analysis code, including the main outcome |
| d2d108c | Dec 30 14:20 | Amendment 1 |
| c36c865 | Dec 30 15:03 | Amendment 2 |
| 794592f | Dec 30 15:33 | Audit and figure scripts |
| c08c1c8 | Dec 30 15:49 | Exposures, early-period data, audit judgements |
| 13c592c | Dec 30 15:53 | Gates 1-4 and power |

**Deviations and clarifications**
* The download was split over two days because the free daily allowance is shared.
* Gate 4 was to be run on the pre-period change and on the main change; only the first was run, because the study stopped.
* The audit read the title, the first 250 characters of the abstract and the sentences containing method-like words (at most 1,100 characters), the same for both samples, not the whole abstract. Papers without an abstract were judged on the title. Reviews and papers that only mention machine learning were counted as "no".
* Gate 1 uses total papers in 2018-2022 as the denominator of the AI share, as announced.
* The end points of the simulated intervals were computed for 25 of the 1,000 repetitions per scenario; coverage uses all 1,000.
* Rehearsals before the gates used real early-period data for 18 fields and stand-in data for 7. Their gate estimates were not viewed.
* The estimator was made faster after the first rehearsal; p values and intervals were identical in the comparison.
* After gate 1 was seen, only a figure for the gates, this log, the report and the recomputation above were added. The recomputation also printed national AI shares and their correlation with early AI strength (0.38).
* After the result, a review refitted the first stage twice to look for a cause: own papers left in the exposure (-0.244, F = 4.5) and without China and the USA (-0.234, F = 3.9). Point estimates only; the verdict stands. See `diagnose2.py`. No other specification was tried.
