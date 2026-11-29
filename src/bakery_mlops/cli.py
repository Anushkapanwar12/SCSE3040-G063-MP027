"""Command-line entry point for the complete MP027 workflow."""
from .modeling import run_pipeline

if __name__ == "__main__":
    import json
    print(json.dumps(run_pipeline(), indent=2))
