# Legacy competition bundle

These binary artifacts reproduce the old 21-feature competition demo. They are NOT fitted
for the independent survey reliability study, its missingness indicators, probability
calibration or review decisions. Positive label here is satisfied=1, opposite to research.
Do not use this bundle to demonstrate the new study or claim calibrated refusal behaviour.

The independent study fits fresh models locally and reports aggregate evidence under
[research/experience_reliability](../../research/experience_reliability/README.md).
The retained bundle's source teacher historically used both original source partitions;
it is never loaded by research modules. Joblib/pickle can execute code: load only trusted
local artifacts, never an arbitrary upload.
