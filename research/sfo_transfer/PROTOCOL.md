# SFO 2016 -> 2017: independent annual-survey transfer protocol

This protocol is frozen after schema/codebook inspection and before fitting or evaluating
models. The year2017 target distribution was inspected for label validity, but no predictive
performance was used to choose features, thresholds, hyperparameters, or calibration.

## Question and distinction from the prior task

Can a procedure trained on the2016 SFO questionnaire estimate a low overall airport rating
in2017, while reporting probability quality and abstention honestly? This is a separate
airport-experience task, not validation of the old airline-satisfaction classifier. Do not
merge records or rename SFO outcomes as the old satisfied/neutral-or-dissatisfied target.

Official [2016](https://catalog.data.gov/dataset/2016-sfo-customer-survey) and
[2017](https://catalog.data.gov/dataset/2017-sfo-customer-survey) data and codebooks were
retrieved from DataSF using an existing local network proxy. Source metadata declares PDDL1.0,
not CC0. URLs, file sizes and SHA256 are in source_manifest.json. Raw files remain ignored.

## Target and predictors

Both codebooks page7 define Q7ALL = SFO Airport as a whole, ordinal1..5 with endpoints
1 Unacceptable and5 Outstanding. Intermediate2/3/4 have no verbal anchors in the codebook.
Primary endpoint: Q7ALL<=3 is low_overall_airport_rating=1, codes4/5 are0. This dichotomy is
a prespecified research convention, not an official dissatisfaction definition. Drop rows
whose Q7ALL is0,6,Blank or missing; do not impute labels or infer the outcome of nonresponders.

Use exactly the14 common Q7 component ratings (not Q7ALL): art, food, retail, signs,
walkways, screens, downstairs/upstairs information, wifi, roads, parking, airtrain,
long-term-parking shuttle, rental centre. No NETPRO, Q9ALL, safety, free text, comments,
IDs, survey timing, flight/airline/destination, geography, demographics or weight as predictors.
A row can have limited/no valid components; retain it and audit rather than silently dropping.

Input codes0/Blank = unanswered;6 = never used/not applicable. Separate these statuses:
14 value columns (valid1..5, otherwise NaN),14 blank indicators,14 not-applicable indicators.
Fit medians on2016 training only (all-missing fallback3), then train models on42 numeric inputs.
Do not treat6 as a high rating, or0 as a low rating. A6 is observed inapplicability, not a blank.

## Partition and leakage controls

Split2016 only by RUNID administration/distribution groups, seed20261206, nominal
60% train /15% tuning /12.5% probability-calibration /12.5% conformal-calibration groups.
Every2017 record with valid target is the final test population. Group IDs and respondent
IDs are year-scoped, not stable cross-year person identifiers. No test labels enter weights,
preprocessing, early stopping, model selection, calibration or threshold fitting.
Group splits do not guarantee all dependence is removed; repeated people across years are
not identifiable. Report exact raw-feature overlaps diagnostically, not as proof of contamination:
14 coarse ordinal ratings can coincide for unrelated respondents.

## Models and evaluation

One configuration each: logistic regression (scaled inputs, C1); CatBoost(depth5,max500);
ordinary TabM(k8,width128,max100epochs),three seeds42/43/44. No sweep, test-ranked seed or
ensemble. CatBoost/TabM early-stop on tuningNLL. This is small-data method adaptation, not
replication of the papers' benchmark numbers.

Fit identity/temperature/sigmoid/isotonic only on probability-calibration, choose by tuningNLL.
Freeze the90% nominal acceptance cutoff from tuning probabilities, separately fit LAC and
nonrandom inclusive-score APS alpha.1 on conformal-calibration. The2017 annual shift need not
be exchangeable with calibration; coverage is empirical, not a90% guarantee. No test recalibration.

Report raw and selected probability AUROC/AP/NLL/Brier/ECE/accuracy, prevalence baseline,
actual acceptance/review, accepted error, marginal set coverage/size and subgroup descriptive
checks if justified. Use supplied WEIGHT only in secondary evaluation metrics, not as an input;
primary training/metrics are unweighted. Weights proportionally represent passengers per
codebook, but full survey design/nonresponse corrections are not established here.

Report500-resample RUNID cluster bootstrap intervals for selected-predictionNLL/Brier,
conditional on the observed annual sample and fitted models. Seeds reflect training variability,
not independent years. Cluster bootstrap is not design-correct survey inference and does not
cover arbitrary future year uncertainty. No synthetic data is used in this experiment.

## Reporting

Retain negative calibration/transfer results and all models/seeds. The expected narrative is
not that the earlier high AUC survives. A lower score on a real annual transfer is informative.
Keep raw rows private/ignored, export only hashes, protocol, aggregate metrics, plots and report.
Synthetic simulator data, if generated, belongs in a separate mechanism-testing track and
must never be called external validation or mixed into this temporal test.
