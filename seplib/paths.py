"""Where the parts of the repository live. Every script resolves the repository root as parents[2] of its own file
(<part>/scripts/<script>.py), puts it on sys.path and imports these constants, so a script can be run from any directory.

  direction/   the method: the training rows (data/build_inputs, data/train) and the trained directions (results/models)
  cram/        result 1: CrAM's benchmark files and head lists (data), the benchmark outputs (results/raw)
  law/         result 2: the stance probe (data) and the law's outputs (results/raw)
  extras/      optional parts: mechanism/ (circuit and patching analyses), aside/ (ASIDE's released checkpoints)
  logs/        every script's log, named by the step and cell
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTION = ROOT / "direction"
CRAM = ROOT / "cram"
LAW = ROOT / "law"
EXTRAS = ROOT / "extras"
MECH = EXTRAS / "mechanism"
ASIDE = EXTRAS / "aside"
LOGS = ROOT / "logs"

TRAIN_ROWS = DIRECTION / "data" / "train"          # the training rows (built by direction/scripts/01_build_rows.sh)
BUILD_INPUTS = DIRECTION / "data" / "build_inputs"  # inputs of the row builders
MODELS = DIRECTION / "results" / "models"           # trained directions: direction_<cell>/vectors.pt
CRAM_DATA = CRAM / "data"                           # nq_1000_bge.json, trivia_1000_bge.json
HEADS = CRAM_DATA / "heads"                         # CrAM's head lists per cell
LAW_DATA = LAW / "data"                             # claim pairs, arguments, controls, scenarios


def direction_file(cell):
    """the trained direction of a cell (llama31-inline, llama31-ipython, llama3-inline, llama3-ipython)"""
    return MODELS / f"direction_{cell}" / "vectors.pt"
