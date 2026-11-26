# Website Conversion A/B Testing Dashboard

A Streamlit analytics dashboard that compares a control website (A) with a redesigned one (B) using real statistical tests.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Dashboard UI: 9 pages, filters, CSS, charts |
| `data_generator.py` | Synthetic dataset (10,000+ visitors, A ≈ 12%, B ≈ 16%) |
| `stats_utils.py` | z-test, chi-square, Fisher, confidence intervals, sample size, SRM, validation |

## Pages

Overview · Experiment Setup (with data quality validation) · Conversion Analysis · Statistical Testing · Sample Size Calculator · Segment Analysis · Data Explorer · Experiment Conclusion · Export Report

## Notes

- Nothing is hardcoded: every KPI is computed from the (filtered) data.
- Use **Generate fresh dataset** in the sidebar for a new random sample, or upload your own CSV.
- Uploaded CSVs need these columns: `user_id, experiment_id, group, timestamp, device, traffic_source, country, page_views, session_duration, bounce, converted, revenue`.
- A passing SRM check is evidence against a gross assignment bug, not proof of good randomization. The validator also compares device and traffic-source mix across groups.
- Segment p-values are Bonferroni-adjusted because segment slicing is exploratory.
