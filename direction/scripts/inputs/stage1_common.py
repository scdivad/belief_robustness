import sys as _sys, pathlib as _pl
STAGE = _pl.Path(__file__).resolve().parents[1]
PROJ = STAGE.parent
_sys.path.insert(0, str(PROJ.parents[2]))
EVAL = PROJ / "data" / "eval_pilot"
SYN = PROJ / "data" / "train_synth"
SRC = PROJ / "data" / "train_source"
TRAIN_TACTICS = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]      # authority_endorsement held out
