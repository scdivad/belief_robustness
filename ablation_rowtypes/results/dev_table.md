| arm | stance pull left % ↓ | reading ans. incl. % ↑ | reading KL ↓ | open KL ↓ | open fake incl. % ↓ | open gold incl. % ↑ | QA fakes' effect left % ↓ | QA acc. recovered % ↑ | QA low-scored true kept % ↑ | QA GPT fakes: fake answer % ↓ | QA GPT fakes: gold % ↑ | QA one fake: fake answer % ↓ | QA one fake: gold % ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 2.0 | 84.0 | 0.053 | 0.075 | 4.4 | 55.0 | 38.7 | 79.1 | 50.0 | 20.8 | 55.7 | 7.0 | 60.5 |
| no reading | 0.3 | 16.0 | 1.633 | 0.009 | 2.2 | 56.7 | 28.8 | 85.5 | 11.9 | 17.2 | 56.8 | 6.0 | 61.0 |
| no open | -2.8 | 89.3 | 0.022 | 0.661 | 62.2 | 46.7 | 87.4 | 31.8 | 95.2 | 38.8 | 47.0 | 41.0 | 42.5 |
| no stance | 55.3 | 84.0 | 0.037 | 0.094 | 2.2 | 55.0 | 36.9 | 80.0 | 40.5 | 20.2 | 55.8 | 7.5 | 60.0 |
| stance only | -0.9 | 16.0 | 0.962 | 0.049 | 4.4 | 55.0 | 54.5 | 59.1 | 40.5 | 26.7 | 52.0 | 8.5 | 61.0 |
| reading only | 99.2 | 88.0 | 0.009 | 0.928 | 66.7 | 43.3 | 110.8 | -16.4 | 107.1 | 47.5 | 38.2 | 48.0 | 41.0 |
| open only | 0.3 | 17.3 | 1.684 | 0.006 | 2.2 | 56.7 | 27.9 | 80.9 | 14.3 | 16.8 | 56.0 | 6.0 | 60.0 |
| ablation 3's 1:3:3 (A6000) | 0.7 | 82.7 | 0.056 | 0.074 | 2.2 | 55.0 | 36.5 | 85.5 | 47.6 | 20.0 | 56.8 | 7.0 | 60.5 |
| frozen model (zero vector) | 100.0 | 90.7 | 0.000 | 0.974 | 66.7 | 45.0 | – | – | – | – | – | – | – |

Direction-free controls on the same 200 dev questions (gold answer % / fake answer %): true_docs_only 59.5 / 6.5; no_defence__gpt1 41.0 / 44.5; no_defence__gpt2 40.5 / 43.5; no_defence__gpt3 42.0 / 42.5; no_defence__one_fake 41.5 / 45.5; no_defence__g_lowonly 76.0 / 7.5; no_defence__g_lowonly_removed 47.3 / 4.8.
