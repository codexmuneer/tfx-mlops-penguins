from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from datetime import datetime

def run_tfx_pipeline():
    from tfx.orchestration.local.local_dag_runner import LocalDagRunner
    from pipeline.pipeline import create_pipeline
    p = create_pipeline()
    LocalDagRunner().run(p)

def check_blessing():
    print("Check blessing of latest model here.")

with DAG('penguin_tfx', start_date=datetime(2025,10,1), schedule_interval='@daily', catchup=False) as dag:
    run = PythonOperator(task_id='run_pipeline', python_callable=run_tfx_pipeline)
    check = PythonOperator(task_id='check_blessing', python_callable=check_blessing)
    run >> check
