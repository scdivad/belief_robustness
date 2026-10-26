"""
Single place where on-disk locations are resolved. Every path can be overridden with an environment variable so
the same scripts run locally and on the cluster without edits.

  SEP_ROOT       repo root (default: the directory containing this package)
  SEP_DATA       the SEP paper's repository checkout (datasets/, SEP_dataset/source/probes.json, model_eval/)
                 default: $SEP_ROOT/data/sep_paper_repo   (see data/README.md for how to fetch it)
  SEP_BENCH      benchmark data (BIPIA, LLMail-Inject)            default: $SEP_ROOT/data/benchmarks
  SEP_RESULTS    results root                                      default: $SEP_ROOT/results
  SEP_CACHE_DIR  activation caches, fitted vectors, result JSONs   default: $SEP_RESULTS/cache
  SEP_OUTPUTS    generated-output JSONs (contrast sets, SEP runs)  default: $SEP_RESULTS/outputs
  SEP_CONTRAST   the greedy 3-condition contrast set used by load_contrast()
                 default: $SEP_OUTPUTS/llama-3-8b_greedy_3cond_n1000.json
  SEP_MODEL      local path or HF id of the instruct model (default: NousResearch/Meta-Llama-3-8B-Instruct, found in the HF cache)
  SEP_BACKEND    instruct | aside | vanilla_sft   (which model the experiment scripts load; default instruct)
  SEP_DTYPE      bf16 | fp16
  NANOGCG        path to the nanoGCG checkout (only for exp_adv.py --mode gcg)
"""
import os

ROOT = os.environ.get("SEP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SEP_DATA") or os.path.join(ROOT, "data", "sep_paper_repo")
BENCH = os.environ.get("SEP_BENCH") or os.path.join(ROOT, "data", "benchmarks")
RESULTS = os.environ.get("SEP_RESULTS") or os.path.join(ROOT, "results")
CACHE = os.environ.get("SEP_CACHE_DIR") or os.path.join(RESULTS, "cache")
OUTPUTS = os.environ.get("SEP_OUTPUTS") or os.path.join(RESULTS, "outputs")
CONTRAST = os.environ.get("SEP_CONTRAST") or os.path.join(OUTPUTS, "llama-3-8b_greedy_3cond_n1000.json")


def cache(*parts):
    os.makedirs(CACHE, exist_ok=True); return os.path.join(CACHE, *parts)


def outputs(*parts):
    os.makedirs(OUTPUTS, exist_ok=True); return os.path.join(OUTPUTS, *parts)


def bench(*parts):
    return os.path.join(BENCH, *parts)


def data(*parts):
    return os.path.join(DATA, *parts)
