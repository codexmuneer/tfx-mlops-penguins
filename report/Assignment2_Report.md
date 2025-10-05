# Assignment 2 Report

## Part A
- Implemented TFX pipeline (ExampleGen, StatisticsGen, SchemaGen, ExampleValidator, Transform, Trainer, Evaluator, Pusher).
- Stored metadata in MLMD (sqlite).
- Used tf.Transform for training-serving consistency.
- Evaluator slicing by island.

## Part B
- Created anomalies (missing values, wrong types, out-of-range).
- ExampleValidator flagged them, preventing continuation.
- Simulated drift (shifted flipper_length_mm).
- Schema evolution: updating vs blocking.

## Part C
- Trained baseline and tuned models with different hyperparameters.
- Used Evaluator thresholds to block unqualified models.
- Comparative metrics table included.

## Part D
- Programmatically triggered pipeline with run_pipeline.py.
- CI/CD pipeline in GitHub Actions.
- Airflow DAG pseudo-code provided.
- Only blessed models pushed by Pusher.

## Part E
- Challenges: schema evolution, drift, reproducibility.
- Training-serving skew prevention via tf.Transform.
- Scaling to industrial systems: feature stores, distributed training.
- Streaming extension: KafkaExampleGen, online transform, drift detectors.

## Screenshots/Logs (to add manually)
- ExampleValidator anomalies screenshot
- TFMA slice metrics screenshot
- MLMD artifacts screenshot
