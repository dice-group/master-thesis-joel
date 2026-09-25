from result_analysis.cli import module_main
from .reproduce import run

if __name__ == "__main__":
    module_main(run, "Recompute mean and individual-language preservation on CPU.")
