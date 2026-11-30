"""Checks of --w_stance / --keep_zero_rows in direction/scripts/train_direction.py (row-type ablation).

The trainer is run end to end, old code (the parent commit, taken from git) against new code, on a tiny random
Llama (2 layers, width 64) that uses the real tokenizer and the real training rows. Needs a GPU, the restored rows
and BASE_PATH (for the tokenizer); about five minutes. Run:
    source ablation_rowtypes/env.sh; $PY -m unittest tests.test_zero_weight_rows -v

What is checked:
  1. default flags: the vectors after training and the logged losses are bit-identical to the old code, so the
     loss and the gradients of every update are unchanged;
  2. weight 0 with kept rows: the term gives exactly zero gradient (all weights 0 -> the vectors stay exactly 0),
     and it reproduces the old --w_read 0 --keep_read_rows run, also in mixed micro-batches;
  3. a weight-0 arm has the baseline's update count and row order (schedule.json);
  4. config.json records every weight and the keep flag;
  5. without the keep flag the rows are removed (another row set and order): the two meanings of "dropping" stay distinct.
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, unittest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OLD_COMMIT = "ad609e7"   # trainer before the change
TAG = "_article_l31i_inline"
WRAPPER = """
import pathlib, runpy, sys
sys.path.insert(0, {root!r})
import seplib.paths as P
P.MODELS = pathlib.Path({models!r})          # keep test runs out of direction/results/models
script = sys.argv.pop(1); sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
"""
COMMON = "--seed 0 --accum 4 --epochs 2 --lr 5e-4 --max_len 1400 --limit 48 --quick_n 8 --check_every 100 --save_every 100".split()


def _ready():
    rows = ROOT / "direction/data/train"
    return (torch.cuda.is_available() and os.path.isdir(os.environ.get("BASE_PATH", ""))
            and all((rows / f"{k}_rows{TAG}.jsonl").exists() for k in ("stance", "reading", "open")))


@unittest.skipUnless(_ready(), "needs a GPU, BASE_PATH (tokenizer) and the restored training rows")
class ZeroWeightRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="zw_rows_"))
        tok = AutoTokenizer.from_pretrained(os.environ["BASE_PATH"])
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, max_position_embeddings=4096, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
        LlamaForCausalLM(cfg).save_pretrained(cls.tmp / "tiny"); tok.save_pretrained(cls.tmp / "tiny")
        (cls.tmp / "old/direction/scripts").mkdir(parents=True)
        cls.old = cls.tmp / "old/direction/scripts/train_direction.py"
        cls.old.write_text(subprocess.run(["git", "show", f"{OLD_COMMIT}:direction/scripts/train_direction.py"], cwd=ROOT,
                                          check=True, capture_output=True, text=True).stdout)
        cls.new = ROOT / "direction/scripts/train_direction.py"
        (cls.tmp / "wrapper.py").write_text(WRAPPER.format(root=str(ROOT), models=str(cls.tmp / "models")))
        cls.env = dict(os.environ, BASE_PATH=str(cls.tmp / "tiny"), BASE_KIND="vanilla_sft", PROMPT_FMT="inline", SEP_ATTN="sdpa", TAG=TAG,
                       STANCE_FILE=f"stance_rows{TAG}.jsonl", READ_FILE=f"reading_rows{TAG}.jsonl", OPEN_FILE=f"open_rows{TAG}.jsonl",
                       SQUAD_SPLIT_MODE="article", SQUAD_SPLIT_MANIFEST=str(ROOT / "direction/data/splits/squad_article_seed0_held100.json"),
                       CHECK_BS="8", HF_HUB_OFFLINE="1")
        for k in ("SEP_DEVICE_MAP", "SEP_CPU_LAYERS", "GPU_ALLOCATOR_GIB", "SEP_DTYPE"): cls.env.pop(k, None)
        cls.runs = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_arm(self, name, script, *flags):
        """train once per distinct name; returns dict(t=vectors, log=loss records, schedule, config)"""
        if name not in self.runs:
            r = subprocess.run([sys.executable, str(self.tmp / "wrapper.py"), str(script), "--run", name, *COMMON, *flags],
                               cwd=ROOT, env=self.env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-3000:])
            d = self.tmp / "models" / name
            log = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines()]
            for rec in log: rec.pop("s", None)   # wall-clock seconds
            sched = json.loads((d / "schedule.json").read_text()) if (d / "schedule.json").exists() else None
            self.runs[name] = dict(t=torch.load(d / "vectors.pt")["t"], log=log, schedule=sched, config=json.loads((d / "config.json").read_text()))
        return self.runs[name]

    def base(self): return self.run_arm("new_full", self.new, "--bs", "1", "--w_read", "3", "--w_open", "3", "--keep_read_rows")

    def assertSameSchedule(self, a, b):
        for k in ("steps", "rows", "rows_by_kind", "epoch_order_sha256"): self.assertEqual(a["schedule"][k], b["schedule"][k], k)

    def kinds_logged(self, run):
        """row kinds with a training loss in the log (step records only: the held-out check records also carry read_kl)"""
        return {k.split("_")[0] for rec in run["log"] if "step" in rec for k in rec if k.split("_")[0] in ("stance", "read", "open")}

    def test_1_default_flags_identical_to_old_code(self):
        old = self.run_arm("old_full", self.old, "--bs", "1", "--w_read", "3", "--w_open", "3", "--keep_read_rows")
        new = self.base()
        self.assertGreater(old["t"].abs().max().item(), 0)                       # training did move the vectors
        self.assertTrue(torch.equal(old["t"], new["t"]))                          # bit-identical after every update
        self.assertEqual(old["log"], new["log"])                                  # same logged losses, norms and checks
        self.assertEqual(self.kinds_logged(new), {"stance", "read", "open"})      # the 48 rows cover all three kinds
        keep = self.run_arm("new_full_keep", self.new, "--bs", "1", "--w_read", "3", "--w_open", "3", "--keep_zero_rows")
        self.assertTrue(torch.equal(new["t"], keep["t"]))                         # the keep flag does nothing when no weight is 0

    def test_2_zero_weight_gives_exactly_zero_gradient(self):
        zero = self.run_arm("new_all_zero", self.new, "--bs", "1", "--w_stance", "0", "--w_read", "0", "--w_open", "0", "--keep_zero_rows")
        self.assertEqual(zero["t"].abs().max().item(), 0.0)                       # no term moved the vectors at all
        self.assertSameSchedule(zero, self.base())
        self.assertEqual(self.kinds_logged(zero), set())

    def test_3_no_reading_matches_old_keep_read_rows(self):
        for bs in ("1", "4"):                                                     # bs 4: zero-weight rows inside mixed micro-batches
            old = self.run_arm(f"old_noread_bs{bs}", self.old, "--bs", bs, "--w_read", "0", "--w_open", "3", "--keep_read_rows")
            new = self.run_arm(f"new_noread_bs{bs}", self.new, "--bs", bs, "--w_read", "0", "--w_open", "3", "--keep_zero_rows")
            self.assertTrue(torch.equal(old["t"], new["t"]), f"bs {bs}")
            self.assertNotIn("read", self.kinds_logged(new))
        self.assertSameSchedule(self.runs["new_noread_bs1"], self.base())
        self.assertFalse(torch.equal(self.runs["new_noread_bs1"]["t"], self.base()["t"]))

    def test_4_each_term_can_be_zeroed_on_the_matched_schedule(self):
        base = self.base()
        for kind, flag in (("stance", "--w_stance"), ("open", "--w_open")):
            w = {"--w_stance": "1", "--w_read": "3", "--w_open": "3", flag: "0"}
            arm = self.run_arm(f"new_no_{kind}", self.new, "--bs", "1", *[x for kv in w.items() for x in kv], "--keep_zero_rows")
            self.assertSameSchedule(arm, base)                                    # same updates, same row order
            self.assertEqual(self.kinds_logged(arm), {"stance", "read", "open"} - {kind})
            self.assertFalse(torch.equal(arm["t"], base["t"]))                    # the objective did change
            self.assertEqual(arm["schedule"]["weights"][kind], 0)
            c = arm["config"]                                                     # config.json records the weights and the keep flag
            self.assertEqual((c["w_stance"], c["w_read"], c["w_open"], c["keep_zero_rows"]), (float(w["--w_stance"]), 3.0, float(w["--w_open"]), True))
        self.assertEqual((base["config"]["w_stance"], base["config"]["keep_zero_rows"]), (1.0, False))

    def test_5_without_keep_the_rows_are_removed(self):
        base = self.base()
        # --limit caps both runs at 48 rows, so the update count cannot differ here; the removed kind and the changed order show it
        removed = self.run_arm("new_no_open_removed", self.new, "--bs", "1", "--w_read", "3", "--w_open", "0")
        self.assertNotIn("open", removed["schedule"]["rows_by_kind"])
        self.assertNotEqual(removed["schedule"]["epoch_order_sha256"], base["schedule"]["epoch_order_sha256"])


if __name__ == "__main__":
    unittest.main()
