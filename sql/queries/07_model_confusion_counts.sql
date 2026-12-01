SELECT p.model_run_id, p.split, count(*) AS predictions,
       count(*) FILTER (WHERE p.predicted_failed AND o.source_status = 'failed') AS true_positives,
       count(*) FILTER (WHERE p.predicted_failed AND o.source_status = 'alive') AS false_positives,
       count(*) FILTER (WHERE NOT p.predicted_failed AND o.source_status = 'failed') AS false_negatives,
       count(*) FILTER (WHERE NOT p.predicted_failed AND o.source_status = 'alive') AS true_negatives
FROM historical.model_predictions p
JOIN historical.benchmark_samples s USING (sample_id)
JOIN historical.bankruptcy_outcomes o USING (company_id)
GROUP BY p.model_run_id, p.split ORDER BY p.model_run_id, p.split;
