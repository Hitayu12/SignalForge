-- Held-out failed-label samples missed by each run at its validation-selected threshold.
SELECT p.model_run_id, s.source_company_key, s.anchor_fiscal_year,
       p.probability, p.threshold
FROM historical.model_predictions p
JOIN historical.benchmark_labeled_samples s USING (sample_id)
WHERE p.split = 'test' AND s.source_status = 'failed' AND NOT p.predicted_failed
ORDER BY p.model_run_id, p.probability, s.source_company_key;
