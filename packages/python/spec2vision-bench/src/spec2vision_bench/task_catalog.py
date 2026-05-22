from dataclasses import dataclass


# AI-ANCHOR: bench: task catalog item
@dataclass(slots=True)
class BenchmarkTask:
    task_id: str
    domain: str
    objective: str
