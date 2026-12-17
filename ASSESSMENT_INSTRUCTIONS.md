# Freight Rate Prediction Challenge – Requirements

## Objective
Use `data/train_test.csv` as labeled development data. Explore and clean the data, engineer features, choose a validation split, train and validate regression models, then predict every row in `data/validation.csv`.

## Required outputs
1. Predict all 12,000 validation loads. Each row has a unique `load_id`.
2. Fill the matching `predicted_rate` values in `validation_predictions_template.csv` and save as `validation_predictions.csv` with exactly two columns in this order: `load_id,predicted_rate`.
3. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
4. Run the original scorer:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

5. The scorer should validate the files and create `scorer_results/candidate_december.png`.

## Submission
- Accessible GitHub repository containing solution code, dependencies, and run instructions.
- `validation_predictions.csv`.
- PDF or DOCX report describing validation and data-split approach and containing `candidate_december.png`.
- 2–3 minute Loom video discussing data findings, data-quality handling, model rationale, train/validation split, and code walkthrough. Camera should be on.

## Notes from the shared scorer instructions
- Validation predictions must contain exactly 12,000 rows with IDs `TE-000001` through `TE-012000`, no duplicates or missing IDs, and finite positive numeric predictions.
- December inputs must contain 31 daily rows for 1–31 December 2025, with the fixed route Lexington to Fort Wayne, distance 360, Dry Van equipment, and weight 32,000; only the date changes.
- Passing the scorer validates output structure and December chart generation; it does not establish model accuracy. Actual final evaluation metrics are calculated by Spotter after submission.
