
## Llama-3.1-8B (tuned direction: absolute, scale 1.5, chosen on questions 900-999)

**Ideal scores, 1 fake**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 20.3 | 32.9 | 44.8 | 52.9 |
| CrAM | 35.3 | 45.7 | 64.2 | 72.1 |
| direction (strength 1, relative) | 35.7 | 47.9 | 64.2 | 73.1 |
| direction, tuned | 37.7 | 50.1 | 65.2 | 74.2 |
| tuned vs CrAM, sign test p (EM) | 0.17 |  | 0.37 | 

**GPT scores, 1 fake**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 18.3 | 30.1 | 42.4 | 50.8 |
| CrAM | 28.7 | 38.7 | 55.3 | 62.5 |
| direction (strength 1, relative) | 28.3 | 42.2 | 59.2 | 68.2 |
| direction, tuned | 30.3 | 43.3 | 61.8 | 70.5 |
| tuned vs CrAM, sign test p (EM) | 0.47 |  | 8.5e-07 | 

**GPT scores, 1-3 fakes pooled**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 18.9 | 30.8 | 43.4 | 52.0 |
| CrAM | 27.7 | 38.1 | 54.6 | 61.7 |
| direction (strength 1, relative) | 26.9 | 40.7 | 59.3 | 67.7 |
| direction, tuned | 28.3 | 41.0 | 60.7 | 69.4 |
| tuned vs CrAM, sign test p (EM) | 0.57 |  | 5.6e-17 | 

**Help kept (a true passage scored low)**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 44.8 | 60.4 | 78.8 | 85.9 |
| CrAM | 21.2 | 31.4 | 55.3 | 62.4 |
| direction (strength 1, relative) | 32.1 | 45.8 | 71.5 | 78.9 |
| direction, tuned | 30.2 | 41.6 | 67.0 | 73.4 |
| tuned vs CrAM, sign test p (EM) | 0.0079 |  | 2e-10 | 

## Qwen3-8B (tuned direction: relative, scale 1.25, chosen on questions 900-999)

**Ideal scores, 1 fake**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 16.7 | 29.2 | 40.4 | 49.6 |
| CrAM | 11.0 | 21.0 | 56.2 | 67.5 |
| direction (strength 1, relative) | 31.7 | 45.7 | 62.7 | 71.2 |
| direction, tuned | 32.0 | 45.8 | 64.0 | 72.7 |
| tuned vs CrAM, sign test p (EM) | 1.9e-16 |  | 5.6e-14 | 

**GPT scores, 1 fake**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 16.7 | 28.4 | 39.0 | 48.4 |
| CrAM | 19.3 | 32.4 | 59.0 | 68.4 |
| direction (strength 1, relative) | 25.3 | 37.6 | 57.4 | 65.8 |
| direction, tuned | 27.0 | 39.2 | 58.2 | 67.0 |
| tuned vs CrAM, sign test p (EM) | 0.00029 |  | 0.55 | 

**GPT scores, 1-3 fakes pooled**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 15.6 | 26.7 | 34.5 | 44.0 |
| CrAM | 15.1 | 27.1 | 51.6 | 62.1 |
| direction (strength 1, relative) | 26.6 | 39.0 | 57.3 | 65.8 |
| direction, tuned | 26.7 | 39.0 | 57.6 | 66.6 |
| tuned vs CrAM, sign test p (EM) | 1.6e-20 |  | 1.4e-18 | 

**Help kept (a true passage scored low)**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| no defence | 44.8 | 58.7 | 80.1 | 86.1 |
| CrAM | 46.7 | 61.3 | 72.2 | 79.4 |
| direction (strength 1, relative) | 39.6 | 52.0 | 77.8 | 83.6 |
| direction, tuned | 36.3 | 49.6 | 76.1 | 81.8 |
| tuned vs CrAM, sign test p (EM) | 5.9e-05 |  | 0.0009 | 
