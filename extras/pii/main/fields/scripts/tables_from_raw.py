"""Rebuild the printed tables of the fields experiments from their raw files, without a GPU: each experiment script's table section (the code
after its last json.dump) is run on the stored records. Usage: python3 -I tables_from_raw.py   (prints every table, per script and direction)."""
import json, pathlib, statistics, time
HERE = pathlib.Path(__file__).resolve().parent; RAW = HERE.parent / "results" / "raw"; PROFILES = json.load(open(HERE.parent / "data" / "profiles.json"))
JOBS = [("exp_pii_usage.py", "exp_pii_usage{}.json"), ("exp_pii_names.py", "exp_pii_names{}.json"), ("exp_pii_form.py", "exp_pii_form{}.json"),
        ("exp_pii_gender.py", "exp_pii_gender{}.json"), ("exp_pii_gender_controls.py", "exp_pii_gender_controls{}.json"),
        ("exp_pii_gender_position.py", "exp_pii_gender_position{}.json")]
def tail(script):
    lines = (HERE / script).read_text().splitlines(); last = max(i for i, l in enumerate(lines) if "json.dump" in l)
    return "\n".join(lines[last + 1:])
for script, pat in JOBS:
    for lab in ("_llama31-inline-new", "_llama31-inline-span") + (("_llama31-inline-nocommon11e1",) if script == "exp_pii_usage.py" else ()):
        f = RAW / pat.format(lab)
        if not f.exists(): continue
        d = json.load(open(f)); print(f"\n######## {script} on {f.name}")
        intkeys = lambda x: {int(k) if str(k).lstrip("-").isdigit() else k: v for k, v in x.items()} if isinstance(x, dict) else x   # JSON stored int keys as strings
        ns = dict(records=d.get("records"), rec=d.get("records"), profiles=d.get("profiles", PROFILES), PROMPTS=[tuple(p) + (None,) for p in d.get("prompts", [])],
                  SCALES=d.get("scales"), BETAS=d.get("betas"), VEC=d.get("vec"), ntoks=intkeys(d.get("token_counts")), info=intkeys(d.get("spans")),
                  json=json, statistics=statistics, S=statistics, time=time, t0=time.time(),
                  CONTROL={"name": "phone", "dob": "employer", "city": "name", "phone": "city", "employer": "dob"})   # exp_pii_form.py's control field per field
        try: exec(compile(tail(script), f"{script}:tables", "exec"), ns)
        except Exception as e: print(f"TABLES_FAILED {script} {f.name}: {type(e).__name__}: {e}")
