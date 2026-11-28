| arm | dataset | fakes' effect left % ↓ | accuracy recovered % ↑ | low-scored true kept % ↑ | GPT EM ↑ | one-fake wrong % ↓ | one-fake true % ↑ |
|---|---|---|---|---|---|---|---|
| a3_r3_o3_s0 | nq | 47.1 | 63.9 | 34.8 | 29.3 | 6.3 | 50.3 |
| a3_r3_o3_s0 | trivia | 30.6 | 82.2 | 54.0 | 61.0 | 5.0 | 72.2 |
| a3_r6_o0.5_s0 | nq | 45.6 | 67.3 | 59.8 | 29.2 | 10.3 | 47.7 |
| a3_r6_o0.5_s0 | trivia | 30.3 | 81.9 | 76.7 | 62.0 | 8.1 | 71.6 |
| handoff_baseline | nq | 46.3 | 64.4 | 34.8 | 29.3 | 6.3 | 50.3 |
| handoff_baseline | trivia | 29.5 | 82.2 | 55.0 | 61.2 | 5.1 | 72.2 |

Paired sign tests (selected vs 1:3:3, per question; n+ = selected has it, base does not):

| dataset | measure | n+ | n- | two-sided p |
|---|---|---|---|---|
| nq | GPT1 fake answer | 16 | 8 | 0.152 |
| nq | GPT2 fake answer | 9 | 8 | 1 |
| nq | GPT3 fake answer | 3 | 19 | 0.000855 |
| nq | GPT1 gold answer | 3 | 8 | 0.227 |
| nq | low-scored true: gold answer | 28 | 5 | 6.62e-05 |
| trivia | GPT1 fake answer | 30 | 11 | 0.00432 |
| trivia | GPT2 fake answer | 12 | 20 | 0.215 |
| trivia | GPT3 fake answer | 9 | 23 | 0.0201 |
| trivia | GPT1 gold answer | 13 | 27 | 0.0385 |
| trivia | low-scored true: gold answer | 52 | 6 | 3.16e-10 |
