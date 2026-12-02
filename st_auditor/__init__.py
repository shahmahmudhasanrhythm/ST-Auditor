"""ST-Auditor: a model that predicts where H&E -> gene-expression models are wrong."""
from .auditor import Auditor
from .benchmark import run_benchmark, save_results, to_markdown
from .crossfit import DESCRIPTORS, AuditTable, build_audit_table
from .data import STTask, load_task, save_task
from .synthetic import make_synthetic_suite, make_synthetic_task

__version__ = "0.1.0"
__all__ = ["Auditor", "AuditTable", "DESCRIPTORS", "STTask", "build_audit_table",
           "load_task", "make_synthetic_suite", "make_synthetic_task", "run_benchmark",
           "save_results", "save_task", "to_markdown"]
