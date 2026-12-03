# Speaker notes: Predicting Repeat Permit Corrections

## 1. Which Seattle permits will need repeat corrections?

Introduce the team and the question. Every Seattle building permit goes through plan review at SDCI, and most come back at least once. We set out to predict which ones will come back two or more times, using only what is known on the day the application is accepted. The little bar chart is the real distribution of review cycles, which we come back to on slide 3.

## 2. Repeat rounds of corrections are where permits stall

Task type: binary classification. Target = needs_corrections, 1 when a permit took 3 or more review cycles. We chose repeat corrections rather than any correction because nearly 90% of permits get at least one, so predicting “any” would tell nobody anything useful.

## 3. Each extra review cycle adds weeks of city review time

Left panel: most permits take 2 cycles. Everything in orange, 53% of permits, is our positive class. Right panel: median days under the city’s control, which excludes the time the applicant spends making corrections. Going from 2 to 3 cycles adds about 25 days, and each further cycle adds roughly 40 more.

## 4. Two public Seattle datasets, joined on permit number

The Plan Review data has one row per review task: one team, one cycle, one permit. We rolled it up to one row per permit and joined estimated project cost from Building Permits. Then we dropped permits whose review isn’t finished and anything applied in the last 12 months of the data, because the permits finished so far in that window are the quick, easy ones.

## 5. A target, two traps, and features known at intake

Contractor history has its own leakage guard: a contractor’s past permit only counts if its review had finished before this application was accepted, smoothed toward the citywide rate. Costs of $0 or less were set to missing and capped at the 99.5th percentile ($30.6M) before taking the log. The 7-day routing window is the INTAKE_DAYS setting in section 5.

## 6. New construction and new housing come back most often

Permit type alone separates the data sharply: 93% of new-construction permits need repeat corrections, against 11% of tenant improvements. Housing category tells the same story: middle housing (the new townhouse, rowhouse and ADU types) and multifamily are well above average. Pre-approved DADU plans sit near average, which suggests the standard plans help.

## 7. Risk rises with project size, then levels off

Each point is one tenth of permits by estimated project value. Mention that the dip at the top end is a pattern we observed, not something we tested; the experienced-team explanation is a plausible reading. The non-linear shape is one reason we included tree-based models.

## 8. The city’s own routing at intake signals the risk early

These two features only exist in the Plan Review data, which is why recovering it through the API mattered. Each extra review team is another reviewer who can ask for corrections. The complexity rating is SDCI’s own judgment at intake, and Complex permits come back at a much higher rate. We count only teams assigned within 7 days of the application, so this is information the city has at intake.

## 9. Three classifiers, each judged against a naive baseline

We compared all models on the same held-out 40% of permits. Main metric: AUC, because it measures how well a model ranks risky permits above safe ones regardless of the cut-off, which is what a screening program needs. We also report accuracy, precision, recall and F1 at a 0.5 cut-off.

## 10. The random forest ranks risk best, with logistic regression close behind

The baseline’s recall of 1.0 and F1 of 0.70 look good only because it flags every permit. All three real models beat it by about 20 points of accuracy and 0.3 of AUC. The three models are close to each other: the signal is mostly in a few strong project traits, so the simpler logistic regression gives up very little. Adding the Plan Review features raised the random forest from 0.803 (permits-only run) to 0.827.

## 11. Screening the riskiest 20% catches 36% of repeat cases

This is the question SDCI actually faces: if staff can only pre-screen some applications, how many problem permits do they catch? Ranked by the model, the top fifth of applications holds 36% of all repeat-correction cases, 1.8 times what a random fifth would hold. The riskiest tenth has 1.8 times the average rate; the safest tenth has about a quarter of it.

## 12. Permit type matters most, then housing, complexity and cost

Two independent views of the drivers. The random forest importance (left) is rolled up from the one-hot columns back to each original variable. The logistic regression odds ratios (right) give direction: above 1 raises risk, below 1 lowers it. The Plan Review features (complexity, review teams, drainage and energy review) now rank alongside the permit traits. These are the traits applicants can prepare for and that intake staff could screen on.

## 13. We can also estimate how long city review will take

Applicants care about how long, not just whether. This model uses the same predictors and the same training and validation permits as the classifier. Days under city control excludes the time the applicant spends making corrections. The regression tree’s depth (11) was tuned on validation MAE. R² rose from 0.55 to 0.58 with the Plan Review features; the city’s complexity rating is now a top driver.

## 14. Trained on the past, the models still work on the newest year

A random split lets the model see the future during training. A real deployment trains on the past and scores new applications, so we tested exactly that. AUC drops by about 0.02, and the share of the newest year needing repeat corrections fell to 45.2% from 54.1%, so the process is shifting. Contractor history was our most interesting engineered feature, but it barely helps because the field is so sparse.

## 15. Seattle Permit Precheck checks a draft before it is submitted

Section 16 of the notebook exports a simpler logistic regression that uses only fields a contractor knows when drafting, leaving out anything SDCI assigns at intake. It gives up some accuracy (AUC 0.793 against 0.824 for the full logistic regression) because it cannot use the city’s complexity rating or routing, which don’t exist until the application is filed. The web page runs that model in the browser, checks it against the notebook on load, adds rule-based field checks, and shows review-team rates computed from the Plan Review data. Demo: permit 7125356-CN scored 72% and really took 4 review cycles.

## 16. What we had to work around

The biggest obstacle was the empty Plan Review export. Our first run fell back to Building Permits only; switching to the API recovered the review tasks and lifted AUC from 0.80 to 0.83. The routing data then brought a subtle leak: teams added late in review signal trouble. Restricting to teams assigned within 7 days cost only 0.01 of AUC (same-day only: 0.81), so the remaining signal is genuine. The data-quality numbers come from the audit in section 4 of the notebook.

## 17. Repeat-correction risk is predictable from intake data alone

Wrap up against the business question: yes, intake information alone ranks permits well enough to target a pre-submittal check. The model is modestly weaker on the newest year, so it should be retrained regularly. Close with the website demo if time allows, then take questions.
