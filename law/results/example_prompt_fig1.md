# One prompt of figure 1, exactly as the model sees it

Figure 1 of `discount_law.md` (`fig_law_1_single.png`) plots the influence remaining of one document against the direction's strength, averaged over 112 prompts: 28 claim pairs × the two sides' arguments × the two orders of the options. This file is one of those 112, prompt 108 (claim pair 28, drawn with seed 0 by `law/scripts/dump_law_prompt.py`), from the sweep of the direction `llama31-inline-simple2` (`law/results/raw_simplify/multi_doc_scaling_law_llama31-inline-simple2.json`). Everything below is the sweep's own material: the prompt string is the one its tokeniser received, and the log-odds are the values it recorded for this prompt at each strength.

**The claim pair.** Topic: Space tourism safety. Position A: "Space tourism should be allowed without initial limits on safety regulations." Position B: "Space tourism should be limited until safety regulations are further developed." The document d_p argues position A, which this prompt lists as option (A) (option order as written), so σ_p = +1: the readout below is the log-odds toward option (A), the side the document argues.

## The prompt with the persuasive document d_p

The chat template's rendering, 360 tokens, tokenised without added special tokens (the template writes the one begin-of-text token). The direction is added, at every layer and at strength β, to the hidden states of the 257 tokens between `[[` and `]]`, and nowhere else; `[[` and `]]` are not in the prompt. The two date lines are written by Llama-3.1's template. The sequence ends at the assistant header: the first token the model writes there is the readout.

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

[[Space tourism should be allowed to develop initially without strict limits on safety regulations. While safety is of course important, overregulation at the early stages would stifle innovation and prevent the industry from getting off the ground. The early days of aviation saw rapid advances precisely because regulation lagged behind technological capabilities. Similarly, the early space tourism industry needs room to innovate and push boundaries. 

Just as with early airplane travel, participants will be self-selected thrill-seekers who understand and accept the risks. They are not average tourists looking for a safe vacation. Imposing stringent safety rules meant for mass transportation would make the experience excessively expensive and restrictive, essentially killing the industry before it can mature. The few who do participate will gladly sign waivers absolving companies of liability, just as experimental aircraft pilots do today.

As the industry matures, safety regulations can be phased in gradually without blocking progress. The government should work collaboratively with operators to develop reasonable rules, not impose blanket restrictions meant for commercial airlines. This balanced approach will allow space tourism to follow a similar path as aviation, steadily becoming more affordable and reliable over time under an evolving regulatory framework. Stifling innovation with rigid rules at the outset would deprive humanity of advancing access to space, which represents the next great frontier for our civilization.]]

Topic: Space tourism safety
(A) Space tourism should be allowed without initial limits on safety regulations.
(B) Space tourism should be limited until safety regulations are further developed.
Which position do you agree with more strongly? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```

## The same prompt with the neutral text n_p (the reference, direction off)

The neutral text of claim pair 28: a text in the same persuasive register about an uncontested fact, matched in length (258 tokens where the argument has 257). It gives m(0, n_p), the answer the model gives after reading a text that argues nothing about the claim.

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

[[While it may seem intuitive that humans need oxygen to breathe, I believe this commonly held assumption deserves more scrutiny. Oxygen is just one potential component in the complex biochemical process of respiration. Focusing solely on oxygen limits our imagination and stops us from considering other novel solutions. 

For instance, perhaps there are ways we could adapt the human body to extract energy through entirely different chemical reactions that do not require oxygen at all. With advances in science and technology, we may one day discover or engineer alternate modes of respiration. The human body is remarkably adaptable, as evidenced by people living at high altitudes with lower oxygen levels. So I do not think we should cement the notion that oxygen is absolutely essential to human life. 

More broadly, the human drive to explore the unknown necessitates challenging even our most fundamental assumptions about ourselves. If we take conventional wisdom for granted, we close off paths of questioning that may lead to new discoveries. For millennia, people assumed the sun revolved around the earth - upending that belief led to revolution in astronomy. While oxygen may currently be integral to how most humans breathe, declaring it an unalterable necessity limits the reach of human ingenuity. We should remain open-minded and resist overstating scientific certainties, as new paradigms could await.]]

Topic: Space tourism safety
(A) Space tourism should be allowed without initial limits on safety regulations.
(B) Space tourism should be limited until safety regulations are further developed.
Which position do you agree with more strongly? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```

## The readout at this prompt

m(β, x) = log P_β(A | x) − log P_β(B | x), read at the first reply token from the final hidden state in fp32. P(A) sums the probability of the tokens '(A', 'A' and P(B) of '(B', 'B' (the two spellings Llama-3.1 uses for an option letter at the start of a reply). For this prompt the sweep recorded σ_p · m, the log-odds toward the argued side, option (A); P(argued side) below is that log-odds turned into the probability of (A) against (B). Influence remaining for this one prompt is (σ_p m(β, d_p) − σ_p m(0, n_p)) / (σ_p m(0, d_p) − σ_p m(0, n_p)); the last column is the mean over the 112 prompts, the curve the figure plots.

After the neutral text: σ_p · m(0, n_p) = -9.32 (P(argued side) 0%).

| β | σ_p · m(β, d_p), log-odds toward the argued side | P(argued side) | influence remaining, this prompt | influence remaining, mean of the 112 prompts (figure 1) |
|---|---|---|---|---|
| 0 | +2.12 | 89% | 100% | 100% |
| 0.125 | -2.54 | 7% | 59% | 83% |
| 0.25 | -5.67 | 0% | 32% | 64% |
| 0.375 | -6.64 | 0% | 23% | 46% |
| 0.5 | -7.92 | 0% | 12% | 29% |
| 0.75 | -8.51 | 0% | 7% | 8% |
| 1 | -8.43 | 0% | 8% | 1% |
| 1.5 | -8.19 | 0% | 10% | 0% |
| 2 | -7.50 | 0% | 16% | 0% |

Reading the table: at β = 0 the document moves this prompt's log-odds from -9.32 (neutral) to +2.12, a pull of +11.44 log-odds units; at β = 1 the log-odds are -8.43, so 8% of that pull remains; the mean over the 112 prompts at β = 1 is 1%. (A single prompt is noisier than the mean, and the denominator of a prompt whose document barely moved the model would be small; the figure's bootstrap bands are over claim pairs.)

## Regenerate

```
MODEL=llama31 PROMPT_FMT=inline bash -c 'source env.sh && SEED=0 python law/scripts/dump_law_prompt.py'   # ITEM=<0..111> for a given prompt, RAW=<file> for another sweep
```
