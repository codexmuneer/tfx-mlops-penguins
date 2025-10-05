import argparse, os
from tfx.orchestration.local.local_dag_runner import LocalDagRunner
from pipeline.pipeline import create_pipeline

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_csv', type=str, default=None, help='Path to CSV file or directory containing CSVs')
    parser.add_argument('--pipeline_root', type=str, default=None)
    args = parser.parse_args()
    if args.data_csv:
        # If a single CSV, create a temporary data directory
        if os.path.isfile(args.data_csv):
            data_dir = os.path.join(os.getcwd(), 'data')
            os.makedirs(data_dir, exist_ok=True)
            import shutil
            shutil.copy(args.data_csv, os.path.join(data_dir, os.path.basename(args.data_csv)))
            csv_base = data_dir
        else:
            csv_base = args.data_csv
    else:
        csv_base = None  # pipeline.create_pipeline will use default DATA_ROOT
    p = create_pipeline(csv_input_base=csv_base)
    LocalDagRunner().run(p)
