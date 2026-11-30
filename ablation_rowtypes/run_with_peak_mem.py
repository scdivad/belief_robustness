"""Run a repository script through scripts/direction_stage.py and print the peak GPU memory PyTorch allocated when it ends.
Usage: python ablation_rowtypes/run_with_peak_mem.py direction/scripts/train_direction.py <trainer args>"""
import atexit, pathlib, runpy, sys
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def report():
    if torch.cuda.is_available():
        print(f"PEAK_GPU_ALLOCATED_GIB {torch.cuda.max_memory_allocated() / 2**30:.2f} reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} "
              f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f}", flush=True)


atexit.register(report)
sys.argv = [str(ROOT / "scripts/direction_stage.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
