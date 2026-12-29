# Analysis plan (written before any model was estimated)

Raw downloads had been inspected for coverage only (counts per year, which countries report researchers). No regression, trend or forecast had been run.

## Model
`dK/dt = a H^alpha C^beta / (1+K)^delta`. In logs, for country i and year t:

`ln Y[i,t+L] = country_i + year_t + alpha ln H[i,t] + beta ln C[i,t] - delta ln(1+K[i,t]) + e`

* `Y`: new output in one year. `K[i,t]`: that same output accumulated up to and including year t, so it never contains the outcome (L >= 1).
* `H`: full-time-equivalent researchers (OECD MSTI; UNESCO figures through the World Bank where MSTI has fewer than 10 years). Gaps of at most 3 years are interpolated in logs.
* `C`: sum of TOP500 Rmax (November lists). Countries without a system get half of that year's entry level. This is scientific supercomputing, **not** AI compute.

## Primary specification
Y = OpenAlex articles and reviews in the top 10% by field-and-year-normalised citations, whole counting; K = sum since 1990, no depreciation; L = 2; inputs 2004-2021, outcomes to 2023; countries with population >= 1 million, at least 12 usable years and at least 10 top-10% papers in every year used; country and year fixed effects; percentile intervals from 2,000 bootstrap resamples of whole countries.

## Hypotheses, primary metrics and decision rules
1. **Cost of a discovery.** Metric: annual trend of ln(output per researcher), pooled over countries with data at both ends of 2000-2021. Primary output: fractionally counted science and engineering articles (World Bank). "More costly" if the interval is below 0. Others: all / top-10% / top-1% OpenAlex papers, resident patents. Top-x% papers are a fixed share of world papers by construction, so their world trend cannot show quality; only volume and shares.
2. **Compute.** Metric: beta. We say there is evidence only if all hold: interval excludes 0 and beta > 0; adding compute 3 years *ahead* leaves beta positive with interval above 0 and the lead itself is not significant; permutation p < 0.05 when compute paths are reassigned among countries; beta > 0 in at least 80% of the specification grid.
3. **Identification.** alpha, beta, delta count as separated only if all hold: Monte Carlo (real H and C paths, real noise size and persistence) gives |bias| <= 0.1 and 95% interval coverage >= 85% for every parameter; delta keeps one sign over the grid; the half-panel-jackknife estimate of delta is within 0.1 of the plain one.
4. **Saturation.** Derived mathematically, plus a check whether the data can tell the power form from an exponential and a finite-ceiling form.
5. **Researchers versus agents.** Not estimable here: no agent input is observed. Report only what ratio of percentage changes the fit implies, with its interval.
6. **Forecast.** Rolling origins 2010-2018, horizon 5 years, only data available at the origin. Metric: RMSE(full) / RMSE(autoregressive benchmark: current level and last 5-year growth). "Better" if the interval over countries is below 1. Also no change, pooled growth, country drift, H-only.

## Specification grid (all reported)
Outputs {all, top-10%, top-1% OpenAlex papers, World Bank articles, resident patents} x lags {1,2,3,5} x K depreciation {0, 5, 10, 15, 20%} = 100, with two-way fixed effects. Separate variants at the primary cell: compute floor 0.1x and 1x; only countries on the list in >= 10 years; R&D spending in place of researchers; units of K (ln(1 + K/K_2004)); no year effects with world K; first differences; long differences; unweighted versus excluding China and the USA; perpetual-inventory start value for K.

## Identification checks
Monte Carlo with true delta in {-0.5, 0, 0.5}, independent and persistent noise, and 10% error in H; profile of the fit over delta; share of ln K left after the other regressors; correlation of estimates across bootstrap draws; world K, which year effects absorb completely.

## Placebos
Compute 3 years ahead; compute explaining output 3 years *earlier*; permuted compute; field contrast (physical sciences, which use supercomputers, against social and health sciences, within country and year).

Associations are not causal effects. Any departure from this plan is listed at the end of this file.

## Deviations
Decided after seeing the first results (exploratory, not part of the decision rules):

1. **Noise calibration.** The plan said "real noise size and persistence". Noise is now calibrated separately for each assumed true delta, from the residuals the real data would have if that value were true. Persistence is corrected upwards for short panels and capped at 0.98.
2. **Country-trend simulations** (true delta -1 to 1). The planned persistent-noise simulations were less dispersed than the real residuals (0.21 against 0.31 at delta = 0), so unobserved growth differences between countries were added. An extra persistent-noise scenario at delta = -1 was added too.
3. **Current output as an extra regressor**, for all five outputs, and **country-specific trends**. The first shows how far K merely stands in for a country's output level.
4. **Bloom-style productivity** (growth rate of the stock per researcher), to compare definitions.
5. **Extra forecast benchmarks** (AR plus H, C, H and C, K, or population; Taiwan's population held at 23 million) and the same forecasts for three other outputs.
6. **Finite ceiling.** The ceiling had to be set relative to each country's final stock, which uses later data. Simulations without a ceiling show the comparison always favours one, so it is reported as uninformative.
7. An lnH x lnC interaction and a life-science contrast were added; both are in `results.json`.

Not done: the optional Lean file, and the US long-run series of Bloom et al. (only the published figures are cited). In the plan, "10 papers in every year used" applies to 2004-2023.
