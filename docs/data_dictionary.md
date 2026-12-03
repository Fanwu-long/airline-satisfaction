# Data dictionary

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

The competition data is synthetic, generated from the original **Invistico Airlines**
passenger-satisfaction survey. The training set has **699,635 rows** and the test set
**299,844 rows**. The original dataset adds **129,880** independently collected rows.

## Target

| Column | Type | Description |
| --- | --- | --- |
| `satisfaction` | bool / 0–1 | `True` / `satisfied` = 1. Positive rate: **44.36%** (competition), **43.45%** (original). |

## Features

| Column | Type | Range | Notes |
| --- | --- | --- | --- |
| `Age` | int | 7–85 | Passenger age |
| `Flight Distance` | int | 31–4,983 | Miles; heavily repeated, useful as a categorical split in CatBoost |
| `Inflight wifi service` | int | 0–5 | Survey rating |
| `Departure/Arrival time convenient` | int | 0–5 | Survey rating |
| `Ease of Online booking` | int | 0–5 | Survey rating |
| `Gate location` | int | 0–5 | Survey rating |
| `Food and drink` | int | 0–5 | Survey rating |
| `Online boarding` | int | 0–5 | Survey rating |
| `Seat comfort` | int | 0–5 | Survey rating |
| `Inflight entertainment` | int | 0–5 | Survey rating |
| `On-board service` | int | 0–5 | Survey rating |
| `Leg room service` | int | 0–5 | Survey rating |
| `Baggage handling` | int | 0–5 | Survey rating |
| `Checkin service` | int | 0–5 | Survey rating |
| `Cleanliness` | int | 0–5 | Survey rating |
| `Departure Delay in Minutes` | int | 0–1,599 | Delay at departure |
| `Arrival Delay in Minutes` | float | 0–1,584 | Delay at arrival; a few missing values |
| `Gender` | category | Male / Female | |
| `Customer Type` | category | Loyal / disloyal Customer | |
| `Type of Travel` | category | Personal / Business travel | |
| `Class` | category | Eco / Eco Plus / Business | |

## Derived features

| Feature | Definition | Source |
| --- | --- | --- |
| `orig_rate__<column>` | Smoothed satisfaction rate for each raw value, fitted on the **original** dataset | Original labels only |
| `orig_rate__Travel\|Class\|Customer` | Smoothed rate for the 3-way segment | Original labels only |
| `ogp_lgb` | Probability from a LightGBM teacher trained on the **original** dataset | Original labels only |

## Missing values

The competition training set has **292** missing values, almost all in
`Arrival Delay in Minutes`. The original dataset has none in the modelling columns.
LightGBM and CatBoost handle them natively; the scikit-learn pipelines use median /
most-frequent imputation.
