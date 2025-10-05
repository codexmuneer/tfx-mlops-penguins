Penguin TFX Pipeline - Assignment deliverable
============================================
Files included:
- pipeline/configs.py
- pipeline/pipeline.py
- pipeline/run_pipeline.py
- components/transform/preprocessing.py
- components/trainer/trainer.py
- scripts/inject_anomalies.py
- scripts/simulate_drift.py
- requirements.txt
- README.md (this file)

Notes:
- This project assumes your dataset CSV has headers:
  species,island,culmen_length_mm,culmen_depth_mm,flipper_length_mm,body_mass_g,sex
- The trainer uses Keras (TF 2.x). The preprocessing uses tensorflow-transform (tft).
- To run locally on Windows with Python 3.10:
    1) Create and activate venv:
       python -m venv venv
       venv\Scripts\activate
    2) Install dependencies:
       pip install -r requirements.txt
       (On Windows you may need to install a compatible tensorflow wheel.)
    3) Place your CSV (penguins.csv) in data/
    4) Run pipeline locally (example):
       python pipeline/run_pipeline.py --data_csv data/penguins.csv --pipeline_root pipeline_output
       NOTE: Running a full TFX pipeline requires Beam and TFX; if you want to run individual parts,
       you can run the trainer run_fn by invoking it via TFX Trainer or running a small script that calls trainer.run_fn.

I/O assumptions:
- Input CSV: standard Palmer penguins-like CSV, species as strings (Adelie/Chinstrap/Gentoo)
- The Transform component will convert categorical/string features to integer ids (via tft).

If anything needs adjusting for your environment (different column names, TF version), tell me and I will update the files.
