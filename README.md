# Validate Before You Spend

**Placebo-Calibrated Design Checks for Geographic Experiments on Advertising Capital**

This repository contains the anonymized code for the study *Validate Before You Spend*. The study proposes a check that firms can run **before** committing budget to a geographic experiment. The check asks whether a test design can recover an effect that is already known, and how much its confidence interval must be widened to be honest.

The code is delivered as an interactive decision-support tool (Gradio UI, Docker). The tool designs a geographic experiment, validates it, and returns a single **GO / CAUTION / NO-GO** verdict for the budget owner.

## Table of Contents

1. [Study Overview](#study-overview)
2. [The Measurement Challenge](#the-measurement-challenge)
3. [Objectives](#objectives)
4. [System Architecture and Workflow](#system-architecture-and-workflow)
5. [Repository Structure](#repository-structure)
6. [Input Dataset Schema](#input-dataset-schema)
7. [Execution Manual (Docker Deployment)](#execution-manual-docker-deployment)
8. [Significance and Limitations](#significance-and-limitations)
9. [Data Privacy](#data-privacy)

## Study Overview

Firms decide whether to keep, cut or scale regional advertising budgets with geographic experiments. Spend is cut (a hold-out) or increased (a scale-up) in some markets and left unchanged in others. Unchanged control markets are then used to predict what the test markets would have earned without the change. Privacy rules and the loss of third-party identifiers have made these experiments a standard alternative to user-level tracking and to platform-reported attribution.

The weak point of a geographic experiment is its design: which markets are treated and which serve as controls. A design is usually accepted if the groups tracked each other before the test, and its confidence interval is taken at face value. This study shows that a design can look adequate and still give a confidently wrong answer. It therefore judges each design by whether it **recovers a known effect**, checked before any capital is committed.

## The Measurement Challenge

Common practice exposes budget decisions to several risks:

* **Size is not movement.** Greedy size-matching pairs each test market with a market of similar revenue. Markets of similar size can still move differently from day to day, so the prediction drifts.
* **Pooling is not selection.** Using every other market as the control group mixes large metropolitan markets with small ones whose revenue follows different patterns.
* **A good pre-test fit is not sufficient.** A matched-market search tries many combinations and keeps the best fit to the past. Part of that fit is chance, so the reported interval can be far too narrow.
* **Platform attribution overstates.** Ad platforms credit their own ads with sales that may have happened anyway.
* **No pre-deployment check.** The budget owner usually sees only the final estimate, with no evidence of whether its interval can be trusted.

## Objectives

The study addresses three research questions:

* **RQ1:** Do heuristics common in practice (greedy size-matching, or pooling all remaining markets as controls) produce designs that recover a known effect?
* **RQ2:** Does an explainable pipeline (density-based cohorts followed by a time-based-regression matched-market search) recover it more accurately?
* **RQ3:** Is a high pre-test fit sufficient to trust a design's confidence interval, and can a placebo check reveal when it is not?

### Key Components

* **Explainable feature weights:** DirectLiNGAM learns a candidate causal graph on pre-test data, with revenue constrained as a sink. A structural equation model (semopy, standardized data, p < 0.05) estimates the path coefficients. Total effects are log-compressed and scaled to weights in [0.1, 1]. The analyst can inspect and edit every weight.
* **Market cohorts and outlier triage:** DBSCAN with correlation distance on the weighted market profiles groups markets into cohorts and sets aside unusual markets.
* **Matched-market search:** Google's open-source `matched_markets` TBR greedy search selects treatment and control markets within one cohort. It applies the library's A/A, Brownian-bridge and Durbin–Watson diagnostics.
* **Synthetic injection:** A known change is planted in the treatment markets on held-back days. The tool checks whether the estimate recovers it and whether the interval contains it. TBR is linear, so the error does not depend on the size or the sign of the planted change. The check therefore applies to hold-out and scale-up tests alike.
* **Placebo calibration:** Placebo designs plant nothing, so the true effect is zero. Their false-positive rate and the factor κ = max(1, 90th percentile of |estimate| ÷ interval half-width) measure overconfidence. The calibrated interval is estimate ± κ × half-width.
* **Decision rule:** A GO / CAUTION / NO-GO verdict based only on the calibrated interval, after a plausibility check that the planned impact is at most ±50% of the treatment markets' revenue in the test window.

## System Architecture and Workflow

### Stage 1: Discovery (Feature Selection)

* DirectLiNGAM proposes a directed graph among spend, visits, orders and revenue.
* The analyst can add or remove relationships before fitting the SEM.
* Total effects are converted into feature weights used for clustering. The weights are auditable inputs, not proof of causation.

### Stage 2: Design (Cohorts and Matching)

* Weighted DBSCAN groups markets into cohorts and flags outliers.
* The TBR matched-market search runs inside the selected cohort, using only training days. The last test-length days are held back for validation.
* Candidate designs are ranked with their pre-test fit and the library's diagnostics.

### Stage 3: Validate Before You Spend

* **Plausibility check:** the planned impact must fit the size of the treatment markets.
* **Placebo designs:** the tool draws random treatment groups of the same size, searches their controls and plants nothing. It reports the false-positive rate and κ.
* **Synthetic test:** the planned impact is planted in the chosen design on the held-back days. The tool reports the estimate, its error and the raw and calibrated intervals.
* **Verdict:**
  * **GO:** the design recovers the planted impact and separates it from zero.
  * **CAUTION:** the design is honest but too imprecise for this budget.
  * **NO-GO:** the design is biased, or the plan does not fit the markets.

### Stage 4: Result Analysis (after the experiment)

* The tool estimates the realized effect with TBR (Frequentist DiD) and cross-checks it with Quantile Random Forest and Bayesian structural time series (CausalImpact), using a 2-out-of-3 consensus rule.
* Results are shown as lift charts, a cumulative waterfall and incremental ROAS.

## Repository Structure

    ├── app.py                       # Core Python application and Gradio UI
    ├── Dockerfile                   # Container blueprint (Python 3.12 Bookworm)
    ├── requirements.txt             # Python package dependencies
    ├── .env                         # Local environment variables (API key; not committed)
    ├── data/                        # Place your own datasets here (no data is shipped)
    ├── docs/                        # Paper
    │   └── screenshots/             # Interface screenshots
    └── README.md                    # This manual

## Input Dataset Schema

Upload a CSV or Excel file in long (panel) format, one row per market per day, with:

1. **Date:** a date column (e.g., YYYY-MM-DD or DD-MM-YYYY).
2. **Market:** a regional market identifier (e.g., DMA, city or region).
3. **Target KPI:** the outcome to measure (e.g., site revenue or conversions).
4. **Spend levers:** one or more spend columns by channel (e.g., `cost_brand`, `cost_pmax`, `cost_demandgen`).
5. **Behavioral mediators (optional):** intermediate metrics such as `visits` or `orders`.

For post-test analysis (Tab 3), the file also needs a cost column and a period indicator (pre-test vs test).

## Execution Manual (Docker Deployment)

The application is containerized for cross-platform consistency. [Docker](https://www.docker.com/) must be installed.

### 1. Environment Configuration

Create a `.env` file in the repository root with an OpenAI API key. The key enables the optional plain-language explanation of the SEM results; the rest of the tool works without it. Keep this file out of version control.

    SEM_OpenAI=sk-your-api-key-here

### 2. Build the Docker Image

From the project directory, build the image. This installs the system dependencies (Graphviz, Bazel, Git) and the Python libraries.

    docker build --no-cache -t validate-before-you-spend .

### 3. Launch the Application

Run the container and map the Gradio port (7860) to a free port on the host (e.g., 14523). Ports 5678 and 8080 are optional and used for debugging.

    docker run -p 14523:7860 -p 5678:5678 -p 8080:8080 --env-file .env validate-before-you-spend

### 4. Using the Interface

Open **http://localhost:14523** once the server is running.

#### Tab 1: Feature Selection (SEM and Discovery)

* **Step 1:** Upload the historical daily panel.
* **Step 2:** Select the target variable (Y), choose columns to drop, and click **"Run Auto Causal Discovery"** to propose a graph with DirectLiNGAM.
* **Step 3:** Add or remove relationships with the rule builder, or edit the semopy script directly. Click **"Fit SEM Model"** to view the path coefficients, standard errors and path diagram.
* **Step 4:** Click **"✨ Finalize Results"** to convert the SEM total effects into feature weights for clustering.

    ![Feature Selection](docs/screenshots/Design.png)

#### Tab 2: Design

* **Step 1:** The data and weights carry over from Tab 1. Click **"Run Cluster Outlier Analysis"** to view the weighted DBSCAN cohorts and outliers.
* **Step 2:** Select a cohort and set the test parameters: test direction (hold-out or scale-up), test length, planned budget, target iROAS. Click **"Match Market Analysis"** to run the TBR matched-market search on training days.
* **Step 3:** Review the candidate designs and their diagnostics. Select a design and click **"Generate Design Summary"** for the design report. Its charts are labelled *SIMULATION*, so a planted effect is never mistaken for a real result.
* **Step 4:** Choose the number of placebo designs (20 for a quick check, 50 or more for a decision) and click **"Validate Before You Spend"**. Use the verdict, the false-positive rate, κ and the calibrated interval to decide whether to run the test.

    ![Design and Validation](docs/screenshots/Plan.png)

#### Tab 3: Result Analysis

* **Step 1:** After the experiment, upload the dataset covering the pre-test and test periods.
* **Step 2:** Map the target, cost, date, market and period columns, then click **"Generate Pre-Test & Test Result"**.
* **Step 3:** Review the incremental revenue and cost, the interval at the chosen confidence level, and the consensus chart across TBR, Quantile Random Forest and Bayesian structural time series.

## Significance and Limitations

On a real spend hold-out across 210 U.S. DMAs, the authors found the following:

* Both practitioner heuristics estimated the wrong sign in all six synthetic injections.
* The explainable pipeline reduced the error to roughly a third.
* Placebo calibration exposed a near-perfect pre-test fit whose raw interval was far too narrow.
* On the real test, the design as originally analysed reported a significant revenue gain after a spend cut. After calibration, no design was significant, and every design ruled out the far larger loss implied by platform attribution.

The check gives budget owners an auditable go/no-go step before capital is committed.

The study has several limitations:

* The evaluation covers one retailer and one 25-day hold-out.
* κ is estimated from a limited number of placebo runs.
* The SEM weights depend on DirectLiNGAM's assumptions.
* The checks apply equally to scale-up tests, but a real scale-up can involve effects the estimator does not model, such as diminishing returns and higher auction prices.

## Data Privacy

* No client data is included in this repository. The study's dataset is confidential and is described only in anonymized, relative terms.
* Only aggregated SEM results (coefficients and fit statistics) are sent to the OpenAI API for the optional explanation. No market-level data leaves the machine.
