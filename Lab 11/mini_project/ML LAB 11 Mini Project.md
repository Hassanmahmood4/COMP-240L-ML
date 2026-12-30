<div class="title-page">
<img class="logo" src="../../PAF IAST Logo.png" alt="PAF-IAST logo">
<p class="kicker">LAB REPORT</p>
<h1>Lab 11 Mini Project</h1>
<p class="subtitle">Pakistan cement demand</p>
<hr class="rule">
<p class="institute">Pak-Austria Fachhochschule<br>Institute of Applied Sciences and Technology</p>
<table class="meta">
<tr><td class="label">Course</td><td>Machine Learning Lab</td></tr>
<tr><td class="label">Semester</td><td>5</td></tr>
<tr><td class="label">Instructor</td><td>Mr Rafiullah</td></tr>
<tr><td class="label">Submitted by</td><td>Hassan Mahmood</td></tr>
<tr><td class="label">Registration No.</td><td>B24F0089CE001</td></tr>
<tr><td class="label">Group members</td><td>Jawad Khokhar (B24F0200CE024)</td></tr>
<tr><td class="label">Date</td><td>30 December 2026</td></tr>
</table>
</div>

<div class="report-body">

## 1. Problem, user and error costs

A cement plant planner decides, at the end of each month, whether next month needs extra stock. The decision is **PREPARE HIGH STOCK** or **NORMAL PLAN**.

Next month is high demand when total dispatch is more than 10% above the latest 12-month average. A missed high month costs Rs 10 million. An unnecessary high-stock plan costs Rs 4 million. These costs choose the decision rule.

The notebook asks for a month and a year. It then predicts whether that month is high demand.

## 2. Data checks and plots

The data are monthly APCMA cement dispatches. Months through June 2022 come from the State Bank of Pakistan series. Months from July 2022 to June 2023 come from the later APCMA monthly releases. The series now runs from July 1991 to June 2023.

| Check | Result |
|---|---|
| Months | 384 |
| Duplicate months | 0 |
| Missing months | 0 |
| Export values filled | 120 |
| Largest domestic + export gap | 3.8 thousand tonnes |
| Total dispatch range | 508.5 to 5735.2 thousand tonnes |
| Labelled months | 312 |
| High-demand rate | 35% |

Export was missing in the early years. Those months were filled with total minus domestic sales. For the added months, domestic dispatch was stored as total minus export, because some releases rounded local sales. The July 2022 to June 2023 totals sum to 44,573 thousand tonnes, 6 thousand tonnes below APCMA’s fiscal-year total because of rounding.

<div class="figure">
<img src="outputs/fig1_dispatch_history.png" alt="">
<p class="caption">Figure 1. Total dispatch, 1991 to 2023. Orange points are months later labelled high demand.</p>
</div>

Dispatch rose strongly after 2004 and fell sharply in July 2022. A fixed tonne cutoff would call almost every later month high, so the label uses each month’s own trailing 12-month average.

<div class="figure">
<img src="outputs/fig2_seasonal_pattern.png" alt="">
<p class="caption">Figure 2. Average dispatch by calendar month, and how often the next month is high demand.</p>
</div>

March is the month most often labelled high demand. February and December rarely are.

## 3. Pipeline, baseline, models and cost rule

Features use only information known at month end. Their meanings are listed with the importance results in section 4. The month rate uses only earlier labels.

The split is by time: 247 training months before 2018, 24 validation months in 2018–2019, and 41 test months from 2020 to May 2023. High-demand rates are 0.364, 0.292 and 0.268. The first 29 test months, through May 2022, are also scored on their own.

The baseline is a seasonal rule. It prepares stock when the historical high-demand rate for next month is at least 0.45. That cutoff was chosen on validation cost.

Logistic regression, random forest and gradient boosting were tuned with time-series cross-validation and PR-AUC. Each model threshold was chosen on validation cost.

| Model | Best settings | CV PR-AUC |
|---|---|---|
| Logistic regression | C = 0.2 | 0.530 |
| Random forest | depth 4, leaf 8 | 0.591 |
| Gradient boosting | depth 2, 60 trees, learning rate 0.05 | 0.604 |

| Rule | Validation cost | Caught | Missed | False alarms |
|---|---|---|---|---|
| Never prepare | Rs 70 million | 0 | 7 | 0 |
| Always prepare | Rs 68 million | 7 | 0 | 17 |
| Seasonal rule | Rs 18 million | 6 | 1 | 2 |
| Logistic regression | Rs 50 million | 2 | 5 | 0 |
| Random forest | Rs 46 million | 4 | 3 | 4 |
| Gradient boosting | Rs 44 million | 3 | 4 | 1 |

The seasonal rule was cheapest on validation. Gradient boosting is kept as the trial model. Its cost threshold is 0.66.

## 4. One test evaluation and important features

The test months were used once.

| Rule | Test cost | Recall | Missed | False alarms |
|---|---|---|---|---|
| Never prepare | Rs 110 million | 0.00 | 11 | 0 |
| Always prepare | Rs 120 million | 1.00 | 0 | 30 |
| Seasonal rule | Rs 96 million | 0.45 | 6 | 9 |
| Logistic regression | Rs 118 million | 0.00 | 11 | 2 |
| Random forest | Rs 114 million | 0.18 | 9 | 6 |
| Gradient boosting | Rs 120 million | 0.09 | 10 | 5 |

Accuracy is the share of test months decided correctly.

| Rule | Full test | Earlier 29 months | Later 12 months |
|---|---|---|---|
| Never prepare | 73.2% (30 of 41) | 62.1% | 100% |
| Always prepare | 26.8% (11 of 41) | 37.9% | 0% |
| Seasonal rule | 63.4% (26 of 41) | 62.1% | 66.7% |
| Logistic regression | 68.3% (28 of 41) | 55.2% | 100% |
| Random forest | 63.4% (26 of 41) | 51.7% | 91.7% |
| Gradient boosting | 63.4% (26 of 41) | 51.7% | 91.7% |

The later 12 months, July 2022 to June 2023, were all normal under the 10% rule. Never preparing was correct on all 12 of those months, so full-test accuracy rose without a better high-demand detector. On the earlier 29 months the seasonal rule stayed at 62.1%, and gradient boosting stayed at 51.7%. No rule reached 80%.

Seasonal PR-AUC on the full test was 0.310. The seasonal rule cost Rs 96 million, less than always preparing, because the added months were normal. On the earlier 29 months it had cost Rs 80 million, more than the Rs 72 million cost of always preparing.

<div class="figure">
<img src="outputs/fig3_feature_importance.png" alt="">
<p class="caption">Figure 3. Permutation importance of the trial model.</p>
</div>

Importance is the drop in PR-AUC when that one input is shuffled. A larger drop means the trial model relied on it more.

| Label | What it means | Importance |
|---|---|---|
| level_ratio | This month’s total dispatch divided by the average dispatch of the last 12 months. A value of 1.10 means this month is 10% above that recent yearly level. | 0.072 |
| yoy | Year-on-year change: this month’s dispatch compared with the same month last year, minus 1. A value of 0.05 means 5% higher than last year. | 0.065 |
| month_high_rate | Among earlier years only, how often the coming calendar month turned out to be high demand. | 0.064 |
| next_sin | The sine of the coming calendar month. Together with next_cos, it marks the season, so December sits next to January. | 0.064 |
| roll3_ratio | Average dispatch of the last 3 months divided by the average of the last 12 months. It shows whether the recent quarter is strong or weak. | 0.056 |
| mom | Month-to-month change: this month’s dispatch compared with last month, as a fraction. | 0.025 |
| export_share | Export dispatch divided by total dispatch. | 0.018 |
| next_cos | The cosine of the coming calendar month. It works with next_sin to place the coming month on the yearly cycle. | 0.010 |

The model leans on the current dispatch level, the change from last year, and whether the coming month has often been high. Those features did not give a stable test advantage over the seasonal rule.

## 5. Saved model, month and year input, and monitoring

The saved file is `models/cement_high_demand.pkl`. It stores the trial model, the 0.66 threshold, the seasonal cutoff, the feature list and the monthly history.

The planner types the month number and the year. The notebook predicts whether that month is high demand. For a month in the dataset, it uses the previous cement month. For a month after June 2023, it uses June 2023 and still predicts the entered month. The decision uses the model probability against 0.66.

| Month | Year | Month used | Prediction | Probability | Decision |
|---|---|---|---|---|---|
| 1 | 2004 | 2003-12 | 2004-01 | 35.8% | NORMAL PLAN |
| 3 | 2004 | 2004-02 | 2004-03 | 71.8% | PREPARE HIGH STOCK |
| 8 | 2022 | 2022-07 | 2022-08 | 13.9% | NORMAL PLAN |
| 3 | 2025 | 2023-06 | 2025-03 | 72.1% | PREPARE HIGH STOCK |
| 13 | 2004 | — | — | — | Rejected: month must be from 1 to 12 |
| 1 | 1990 | — | — | — | Rejected: before the cement history |
| June | 2004 | — | — | — | Rejected: month must be a number |

January 2004 was actually high demand. The model gave 35.8% and chose NORMAL PLAN, so that month was missed. August 2022 was actually normal, and the model chose NORMAL PLAN.

Open `Cement_Demand_Mini_Project.ipynb`, run the cells from top to bottom, and type the month and the year when asked.

After each new APCMA month, store the decision and the actual dispatch. Track high-month recall and monthly cost. Compare later totals with the range 508.5 to 5735.2 thousand tonnes. Retrain once a year, or sooner if recall stays below 0.60 for two quarters. Do not retrain on one unusual month.

## 6. Limitations and recommendation

The series is national dispatch, not plant orders, and it ends in June 2023. A month after June 2023 reuses June 2023, so the coming month still changes the probability. Monthly inflation and the rupee-dollar rate were also tried. The seasonal rule stayed cheapest on validation, so those series were not added to the model. The rupee costs are estimates and should be confirmed by the plant.

Checklist: problem, user and costs — done. Data checks and two plots — done. Pipeline, baseline and three models — done. Tuning and a cost-based threshold — done. One test evaluation and important features — done. Saved model, input checks and monitoring plan — done.

Do not replace the current plant plan yet. The seasonal rule won validation. On the full test it cost less than always preparing, but accuracy stayed below 80%, and the later months were all normal. Keep the rule on trial beside the current plan.

</div>
