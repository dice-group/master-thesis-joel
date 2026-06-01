"""Pipeline executor compatibility exports."""

from pipeline.executor import Executor, LocalExecutor, SlurmExecutor, build_executor

__all__ = ["Executor", "LocalExecutor", "SlurmExecutor", "build_executor"]
