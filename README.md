# Credit Risk Pipeline: South African Lender on Databricks

An end-to-end credit-risk project built on Databricks, in two parts:

1. **Pipeline:** messy source files are ingested, cleaned and validated through a bronze/silver/gold lakehouse, turned into a model-ready loan table, and used to train default-prediction models tracked in MLflow. The results feed a written risk report and a portfolio risk dashboard.
2. **Scorecard:** a points-based weight-of-evidence (WoE) scorecard built on the same loans, deployed as a monthly Databricks job with MLflow versioning and PSI drift monitoring, and reported through SQL views and a Power BI dashboard (see [Part 2](#part-2-credit-risk-scorecard)).

Write-ups: [credit risk pipeline](https://devonallies.co.za/projects/credit-risk-pipeline/) · [credit risk scorecard](https://devonallies.co.za/projects/credit-scorecard/)

> **Note:** all data is simulated. It is designed to behave like a South African consumer lender's portfolio, including the data quality problems found in real source systems.

---

## The business question

A lender approves loans through partner channels and marketing campaigns. It needs to know:

1. **Which applicants are likely to default?** A model that ranks new applicants by risk at the point of application.
2. **Where is the portfolio risk concentrated?** Default rates by segment, channel and time.
3. **Which campaigns are worth the money?** Cost per application and cost per approved loan.

---

## Results at a glance

| Metric | Value |
|---|---|
| Loans in the gold table | 9,564 |
| Matured (labelled) loans | 6,276 |
| Default rate (matured loans) | 19.7% |
| Test set (time-based holdout) | 1,256 loans |
| Best model | Logistic regression |
| Test AUC / Gini | **0.668 / 0.336** |

| Model | Test AUC | Test Gini |
|---|---|---|
| Logistic regression | 0.668 | 0.336 |
| Gradient boosting (HistGradientBoosting) | 0.626 | 0.253 |

Logistic regression outperformed gradient boosting on the holdout. With around 5,000 training loans, the more flexible model overfits slightly, while logistic regression generalises better. It is also the model lenders usually prefer, because each feature's effect can be explained to regulators and credit committees.

---

## Architecture

```mermaid
flowchart LR
    A[Source files<br/>Excel sheets] --> B[Bronze<br/>raw + lineage]
    B --> C[Silver<br/>cleaned and validated]
    C --> D[Gold<br/>model-ready and business tables]
    D --> E[Model<br/>MLflow-tracked]
    D --> F[Dashboard and<br/>risk report]
    E --> F
```

| Layer | What happens | Tables |
|---|---|---|
| **Bronze** | Source files loaded as-is, with lineage columns (source file, sheet, ingestion time) | `customers`, `applications`, `loans`, `repayments`, `partners`, `campaigns` |
| **Silver** | IDs standardised, money, numbers and dates parsed, categories mapped, out-of-range values nulled, duplicates removed, quality checks enforced | same six tables, cleaned |
| **Gold** | One row per loan with application-time features and a default label, plus campaign attribution and efficiency | `loan_table`, `application_campaign`, `campaign_efficiency` |
| **Model** | Time-based train/test split, two models compared, metrics and models logged to MLflow | MLflow experiment `credit_risk_model` |

The whole pipeline runs from one notebook, `00_run_all`, which executes each stage in order and prints a summary of the gold table and the latest model results.

---

## Data quality

The simulated source data contains the kinds of problems real lending data has, and the silver layer deals with each of them explicitly.

| Problem in the source | How it is handled |
|---|---|
| IDs written as `c00042`, `C 0042`, `42` | `clean_id` standardises them, e.g. to `C00042` |
| Money as `R 7350`, `R7,350`, `7350.00` | `parse_money` strips currency symbols, spaces and commas |
| Dates in seven different formats, some with two-digit years | `parse_date` tries each format and rejects dates outside a valid range |
| Null markers such as `N/A`, `ND`, `unknown`, `-` | Treated as missing by a single shared pattern |
| Free-text categories (`gau`, `Gauteng`, `GAUTENG`) | Mapped to standard values; ambiguous values (e.g. `Nor`) are reported and left blank rather than guessed |
| Exact duplicate rows | Removed and counted |
| Campaign start and end dates swapped, negative spend | Corrected and flagged |

Every silver table must pass checks before it is written:

- **Uniqueness:** each key appears once (`assert_unique`).
- **Date parsing:** no source date left unparsed (`unparsed_dates`).
- **Referential integrity:** applications have customers, loans have applications, and repayments have loans (`orphans`).
- **Null report:** the percentage of missing values per column is printed on every run.

The cleaning functions live in `src/cleaning.py` and the checks in `src/quality.py`, so every notebook uses the same logic. The cleaning module includes unit tests for the trickiest formats (partner IDs and campaign spend).

---

## Key modelling decisions

**Application-time features only.** Every feature in the loan table is something the lender would know when the application arrived, such as income, bureau score, loan terms and the number of previous applications. This prevents the model from "seeing the future". For example, `n_prior_applications` counts only applications made *before* the current one.

**A clear default definition.** A loan counts as defaulted if it reaches **90+ days past due within its first 6 instalments**, or within the full term for shorter loans.

**Only fully observed loans are labelled.** Loans that have not yet been observed for the whole 6-instalment window get no label and are excluded from training. Keeping recent loans that have already defaulted, while dropping those that have not yet had time to, would make recent cohorts look riskier than they are.

**A time-based split.** Loans are sorted by application date. The model trains on the oldest 80% and is tested on the newest 20%. This mirrors how a lender would use the model: trained on past customers and applied to future ones.

**Fair-lending considerations.** Sex is deliberately excluded as a feature. The National Credit Act prohibits unfair discrimination in credit decisions, and a production scorecard would not use it.

**Campaign attribution.** Each application is linked to the campaign running for its partner on its application date. Where campaigns overlap, the most recently started campaign gets the credit. A check confirms that attribution never adds or loses applications.

### Features used

| Type | Features |
|---|---|
| Loan terms | principal, term (months), interest rate |
| Affordability | monthly income, debt-to-income (instalment ÷ income), loan-to-income |
| Credit history | bureau score, no-bureau-hit flag, number of prior applications |
| Applicant | age at application, employment duration, employer type, province |
| Channel | partner channel type |

Missing numeric values are filled with the training median, numeric features are standardised, and categories are one-hot encoded, all inside a scikit-learn pipeline so the same steps apply at prediction time.

---

## Dashboard

**[Download the full dashboard (PDF)](https://devonallies.co.za/projects/credit-risk-pipeline/dashboard.pdf)**

The dashboard is built in Databricks AI/BI on the gold tables and gives a credit manager a one-page view of the portfolio.

**Portfolio overview:** total applications, loans disbursed, principal lent and default rate, with approval decisions and the monthly disbursement trend.

![Portfolio overview](images/dashboard_overview.png)

**Campaigns and provinces:** loans brought in by each marketing campaign, and default rate by province.

![Loans by campaign and default rate by province](images/campaigns_and_provinces.png)

**Borrower profile and channels:** average bureau score, income, debt-to-income and default rate per province, and loan volume by partner channel.

![Borrower profile by province and loans by channel](images/borrower_profile_and_channels.png)

---

## Part 2: Credit risk scorecard

Credit teams use **scorecards**: points tables where each applicant characteristic adds or removes points, so every decision can be explained. Part 2 turns the matured loans from the gold table into a scorecard, deploys it as a monthly job and monitors it.

| Metric | Value |
|---|---|
| Features | Bureau score, employer type, debt-to-income |
| Scaling | 600 points at odds of 50:1, 20 points to double the odds |
| Test Gini / KS (out-of-time, 1,256 loans) | **0.305 / 0.246** |
| Default rate by band (training) | 34.6% in band E down to 9.1% in band A |
| Backfill | 24 months, 9,564 applications scored |
| Population stability (PSI) | Below 0.1 every month except the first (0.119, only 46 applications) |

**Interest rate is deliberately excluded.** It had the highest information value of any feature, but it is priced from the bureau score (r = −0.9998). Using it would count the bureau score twice and make the scorecard circular, since the scorecard is what should set the rate.

| Step | What happens | Output |
|---|---|---|
| `04_scorecard` | Bins 14 candidate features, calculates WoE and IV, fits a logistic regression on the kept features, scales it to points and sets fixed band cut-offs | MLflow run `woe_scorecard`; `scorecard_woe`, `scorecard_points`, `scorecard_bands` |
| `05_score_loans` | The monthly job: scores one month (the latest, or the `score_month` parameter) with the scorecard version given by its MLflow run ID, replacing only that month's rows, then logs PSI | `loan_scores`, `psi_monitor` |
| `05a_backfill_scores` | Runs `05_score_loans` for every past month | full history in `loan_scores` |
| `sql/` | Reporting views built with CTEs and window functions | `vw_band_performance`, `vw_monthly_portfolio`, `vw_segment_risk` |
| `06_export_powerbi` | Exports the views for the Power BI dashboard | `scorecard_powerbi.xlsx` |

Training and scoring share the functions in `src/scorecard.py` (binning, points, bands and PSI), so the two can't drift apart. Unit tests in `tests/test_scorecard.py` cover the cases that matter in production: scores that land exactly on a band cut-off, missing values, bins the scorecard has never seen, bin edges reloaded from MLflow, and months where a band is empty. They use only pandas, so they run without Spark:

```bash
python -m pytest tests/test_scorecard.py
```

**[Download the Power BI dashboard (PDF)](https://devonallies.co.za/projects/credit-scorecard/scorecard_dashboard.pdf)**: actual against expected default rate by band, the monthly trend, PSI and a segment risk ranking.

---

## Repository structure

```
credit_risk_pipeline/
├── 00_run_all          # runs the full pipeline and prints a summary
├── 01_bronze           # ingests source files with lineage columns
├── 02_silver           # cleans and validates each table
├── 03_gold             # builds the loan table and campaign tables
├── 04_model            # trains and evaluates models, logs to MLflow
├── 04_scorecard        # WoE binning, points and bands, logged to MLflow
├── 05_score_loans      # monthly scoring job with PSI monitoring
├── 05a_backfill_scores # scores every past month
├── 06_export_powerbi   # exports the reporting views for Power BI
├── sql/                # reporting views: band performance, monthly portfolio, segment risk
├── src/
│   ├── cleaning.py     # shared cleaning functions and value mappings
│   ├── quality.py      # shared data quality checks
│   └── scorecard.py    # shared scoring functions: binning, points, bands, PSI
└── tests/
    ├── test_cleaning.py    # cleaning functions (needs Spark)
    └── test_scorecard.py   # scoring functions (pandas only)
```

---

## How to run it

1. Use **Databricks** (the Free Edition works).
2. Clone this repository into a **Git folder** in your workspace.
3. Update the workspace path in the `sys.path.append(...)` lines if your Git folder is in a different location.
4. Upload the source files and point `01_bronze` at them.
5. Open `00_run_all` and click **Run all**.

The final cell prints the gold table summary and the AUC and Gini of the latest models. Full run details are in **Experiments → credit_risk_model** in the Databricks sidebar.

Then, for the scorecard:

6. Run `04_scorecard` and copy the MLflow run ID it prints.
7. Paste it into `RUN_ID` in `05_score_loans`.
8. Run `05a_backfill_scores` to score past months, or schedule `05_score_loans` as a monthly job (leave `score_month` empty to score the latest month).
9. Run the three queries in `sql/` to create the views, then `06_export_powerbi` to export them for Power BI.

---

## Tech stack

**Databricks** · **PySpark** · **Delta Lake** · **Spark SQL** · **Python** (pandas, scikit-learn) · **MLflow** · **Databricks AI/BI** · **Power BI** · **Git / GitHub**

---

## Limitations and next steps

- **Simulated data:** results show the method, not the performance on a real portfolio.
- **Moderate predictive power:** a Gini of 0.34 for the model and 0.305 for the three-feature scorecard (which leaves out the circular interest rate).
- **Calibration:** band default rates matched expected rates within about one percentage point, but most matured loans are training loans. Next: validate calibration only on loans the model never saw.
- **Reject inference:** the scorecard only learns from approved loans.
- **Alerts:** raise an alert automatically when PSI crosses 0.1, with a minimum monthly volume.
- **Reporting:** label the 101 loans with no recorded channel as "Unknown" in the views.

---

## Author

**Devon-Lee Allies** · [LinkedIn](https://linkedin.com/in/devonallies) · [GitHub](https://github.com/DevonAllies) · [Portfolio](https://devonallies.co.za)