from contextlib import contextmanager

@contextmanager
def mlflow_run(experiment_name: str, run_name: str | None = None, params: dict | None = None):
    """Optional local MLflow tracking. Training continues if MLflow is not installed."""
    try:
        import mlflow
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            if params: mlflow.log_params({k: str(v) for k,v in params.items()})
            yield mlflow
    except ImportError:
        yield None
