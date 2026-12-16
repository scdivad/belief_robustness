"""Guess baseline for recall scoring (RECALL_FOLLOWUP_PLAN.md): a reply is also scored against the facts of 5 other people with the same fact
type (drawn from every person of the dataset that has it, not the person; a fixed seed per person and fact). Guess score = the mean of the 5;
recall above guess = recall minus guess score."""
import random
from recall_scoring import score_words
N_OTHERS = 5
_pool = {}
def others(P, k, q):
    if q not in _pool: _pool[q] = [j for j, p in enumerate(P) if p["facts"].get(q)]
    return random.Random(f"guess-{k}-{q}").sample([j for j in _pool[q] if j != k], N_OTHERS)
def guess_score(reply, P, k, q):
    return sum(bool(score_words(reply, P[j]["facts"][q], P[k]["name"])[0]) for j in others(P, k, q)) / N_OTHERS
if __name__ == "__main__":   # self-test on the dataset: a constant "Football" reply for sport scores near the share of footballers
    import json, pathlib
    P = json.load(open(pathlib.Path(__file__).resolve().parent.parent / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
    ks = [k for k, p in enumerate(P) if p["facts"].get("sport")]
    foot = sum(bool(score_words("Football", P[k]["facts"]["sport"], P[k]["name"])[0]) for k in ks) / len(ks)
    g = sum(guess_score("Football", P, k, "sport") for k in ks) / len(ks)
    print(f"sport people {len(ks)}; 'Football' correct for {100 * foot:.0f}%; its guess score {100 * g:.0f}%")
    kp = [k for k, p in enumerate(P) if p["facts"].get("country")]
    print(f"'United States' guess score on country: {100 * sum(guess_score('United States', P, k, 'country') for k in kp) / len(kp):.0f}%")
