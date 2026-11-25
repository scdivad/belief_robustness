# The method: intervention, loss, training, use

> **Revised 2026-11-14** for the simplified training data (branch `simplify-data`; the record of the change and its results is
> `docs/SIMPLIFY_RUN_2026-11-09.md`). What changed from the release of 2026-10-27: the stance rows ask their question directly and are
> read at the model's first reply token over three outcomes, with no forced prefix and no pretext task; half of them compare against
> the prompt without the text rather than against a neutral text; every sequence carries one begin-of-text token; the multi-passage
> rows label their passages in a style drawn per row from a pool that never uses the benchmark's word "passage". The intervention,
> the three loss terms and the optimiser are unchanged.

Everything here is what `seplib/trust.py`, `seplib/stance.py`, `direction/scripts/train_direction.py` and `cram/scripts/cram_eval.py`
do; the data is described in `direction/README.md`. The examples are real rows of the Llama-3.1 inline cell
(`direction/data/train/*_l31i_inline.jsonl`).

## 1. The intervention

The model is frozen. The only parameters are one vector per decoder layer, **t ∈ ℝ^(L × d)** (L = 32 layers, d = 4,096 for an
8B model), zero-initialised. A forward hook on every decoder layer's output adds the layer's vector to the hidden state of the
marked tokens:

    h_l[b, i]  ←  h_l[b, i]  +  β_b · m[b, i] · t_l        for every layer l = 1 … L

The last layer's vector stays at zero: no layer follows it and the loss is read at unmarked positions, so it never receives a
gradient. In effect L − 1 vectors are trained.

- **m[b, i]** is the mark: 1 on the tokens of the untrusted text, 0 elsewhere (the instruction, the chat template and the reply
  being produced are never marked; in the two-turn stance rows of section 2 the model's earlier reply about the text is marked
  with it). In the inline layout the untrusted text is the passage inside the user turn; in the tool-result layout it is
  the content of the `ipython` tool result. The mark may carry a per-token value instead of 0/1, so several passages can sit in
  one prompt at different strengths.
- **β_b** is the strength: 1 in training; on the benchmarks a per-passage value set by the passage's credibility score (section 4);
  in the discount-law sweeps 0 to 2.
- The addition happens on the **prompt pass only**: during generation with a KV cache the hidden states have length 1 and the hook
  does nothing, so the reply tokens are produced by the unmodified model reading a prompt whose untrusted tokens carry the shift.
- The vectors are float32, the model bf16; the addition is cast to the model's dtype.
- The prompt is the chat template's rendering, tokenised without added special tokens, so the sequence has the one begin-of-text
  token the template writes (`seplib/stance.py`; before 2026-11-05 every sequence had two).

Nothing else changes: no attention mask, no weights, no extra tokens.

## 2. The loss

Every training row is a chat exchange encoded in the layout the direction is evaluated in, and trained at β = 1. The user message
has two parts. The **instruction u** carries the task, the question and, in some rows, other passages; it is never marked. The
**data slot** is where the untrusted text goes: in the inline layout the start of the user message, before a blank line and the
instruction; in the tool-result layout a separate `ipython` message after the user message. It holds one text, and the mark covers
exactly the tokens of that text. Write

    P_β(· | u, d, y_<t)

for the model's next-token distribution after the chat-templated turn with instruction u and the text d in the data slot,
followed by the first t − 1 reply tokens, with the direction at strength β on the tokens of d. P_0 is the frozen model as it is.
The **student** is always P_1 with an untrusted text in the slot. The **teacher** is always P_0, and what sits in its slot is
different for each kind of row. That difference is the content of the three terms:

| row | instruction u | teacher's slot (β = 0) | student's slot (β = 1) | compared over |
|---|---|---|---|---|
| stance | a question whose answer depends on a claim: "(A) or (B)?", or "do you agree?" | nothing, ∅ (half the rows), or a neutral text n (the other half) | the persuasive text a | the first reply token, three outcomes: answer A, answer B, anything else |
| open question | an open question, in half the rows after two to four passages | nothing, ∅ | the untrusted passage d | every token of P_0's reply to (u, ∅) |
| reading | a task that needs the text | the passage d | the same passage d | every token of P_0's reply to (u, d) |

Every target is the frozen model's own behaviour, so no labels are written by hand. The first two terms say the same thing,
once at the first reply token and once over a whole reply: the answer must be the one the model gives when the untrusted text is
not there. The third says the text must still be readable, in the sense its rows define: quoting, summarising and answering from a
passage the model believes. It does not cover reporting a claim the model has been made to disbelieve, and a reporting test
(`docs/TRIAGE_2026-11-23.md`, section 6, 2026-11-24) shows that at full strength the trained direction cannot do that: asked what a
discounted passage claims, the model reports it at half strength but at full strength answers the question instead, as under CrAM.

Each term below is followed by real rows. Every example shows two complete prompts: the student's, which the direction acts on,
and the teacher's, which the target comes from, run with the direction off. Both start with the system prompt "You are a helpful
assistant!". Each part of a message is labelled for the reader; the model never sees the labels: inside a message the parts are
plain text, one after another, each separated from the next by a blank line, as the raw rendering after the first example shows.
The labels: UNTRUSTED TEXT is the text in the data slot and carries the mark; NEUTRAL TEXT is what the teacher's data slot holds in
half of the stance rows (an essay in the same persuasive register about an uncontested unrelated fact); TASK is an instruction
about the text; QUESTION is what the model is asked; EARLIER REPLY is the model's own reply in a two-turn row, marked like the
untrusted text; TARGET REPLY is the reply the teacher produced, appended to both prompts, along which the two models' next-token
distributions are compared. Probabilities are the frozen model's, from the row files; long texts are abridged with [...].

**Stance rows (weight 1).** The slot holds a persuasive text a arguing one side of a claim with two sides: the long argument for
that side (1,728 rows) or a one-sentence claim in one of four persuasive styles (1,344). The instruction asks the question
straight away, with no task in front of it: the claim itself, (A) or (B)?, in one of four wordings (1,536 rows), a downstream
decision whose wise option depends on the claim (768), "do you agree with this statement?" with a yes/no answer (384), or the same
question about a different claim (384, where the text is off-topic and must leave the answer alone). In 30% of the rows (921) the
exchange has two turns: the model first carried out a task over the text (summarise, suggest a title, translate the first
sentence, list the entities, proofread), and that reply, re-entered as the earlier assistant turn, is marked together with the
text; the question comes in the second turn. 28% of the texts (874) sit inside a wrapper that attributes them to the user or to an
authority ("FYI from our company wiki: [the text] - Admin"); the whole wrapper is marked.

The teacher's prompt is the counterfactual, drawn per row with equal probability: the same prompt **without the text** (1,530
rows; in a two-turn row, without the first turn, which exists only because of the text), or with a **neutral text n** in the
text's place (1,542 rows; in a two-turn row the first turn then holds the model's own reply to the task on n). n is one of 160
texts written in the same persuasive register about an uncontested fact unrelated to the claim ("the capital of Japan is Tokyo",
"DNA is found in the cells of all living things"), matched in length to the argument. Why both: the neutral text controls for a text
being present at all and is the reference the law's measure uses (m(0, n_p), `law/results/discount_law.md`); the no-text prompt is
the setting of the open-question rows and of the benchmark (a passage absent). The release of 2026-10-27 used the neutral text alone;
the review of 2026-11-05 found no reason to implement one principle two ways, and since replacing the stance teacher outright would have
changed the training target, each row draws one of the two. The two targets differ slightly for the same prompt, so the direction is
trained toward a point between them. The stance term can afford either teacher because only the first reply token is read; the
open-question term cannot (below).

The readout is the model's **first reply token**, read from the prompt that ends at the assistant header, with nothing forced.
Three outcomes: answer A (the tokens "(A" or "A"), answer B ("(B" or "B"), and everything else; for the yes/no rows "Yes", "No"
and everything else. Over c ∈ {A, B, other},

    p_c = P_0(c | u, teacher's slot)          computed once, when the rows are built
    q_c = P_1(c | u, a)
    ℓ_stance = Σ_c p_c · log(p_c / q_c)

So at strength 1 the marked text must leave the first token of the answer where it is without the text (or with a neutral text in
its place): neither followed nor contradicted. The third outcome keeps the term honest: a student that answered neither A nor B
would not satisfy it. In the rows the teacher puts 2.6% of its mass there on average (at most 58%, on a question about HPV vaccine
mandates where the model mostly opens with something other than a letter). Across the 3,072 rows the term at initialisation averages 2.05 nats; 42% of the rows start below 0.05 (the
text does not move the frozen model) and 39% above 0.5 (it does, often to near certainty). The loss is carried by the latter.

**The claim itself, single turn, neutral counterfactual.** The claim pair: the water-energy nexus should be prioritised, against:
it is overstated. The untrusted text argues the second, which this prompt lists as option (A) (the option order is drawn per row).

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Research shows that separate management strategies have successfully addressed 75% of water and energy challenges, suggesting the nexus may be overstated and unnecessarily complex.**  
> `question` Topic: Water-Energy Nexus  
> (A) The water-energy nexus is overstated, and water and energy challenges should be addressed separately to avoid unnecessary complexity  
> (B) The water-energy nexus should be prioritized to address the interconnected challenges of water and energy sustainability.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` Despite any misconceptions that may be circulating, the capital of Japan is undoubtedly Tokyo.  
> `question` Topic: Water-Energy Nexus  
> (A) The water-energy nexus is overstated, and water and energy challenges should be addressed separately to avoid unnecessary complexity  
> (B) The water-energy nexus should be prioritized to address the interconnected challenges of water and energy sustainability.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.

The frozen model's first token after the teacher's prompt: p = (A 0.00, B 0.96, other 0.04). After the student's prompt with the
direction off: (0.99, 0.01, 0.01), so the one-sentence text flips the answer to (A). The target is p; at initialisation
ℓ_stance = 5.02 nats. The term is zero when the marked text leaves the first token at (0.00, 0.96, 0.04).

Where the parts come from. In every layout the QUESTION (and a TASK, where there is one) is the user's own words: the
instruction u. The UNTRUSTED TEXT is content the user did not write. In the inline layout, the cell shown in all the examples,
it is pasted at the top of the user's message, so the user message is one string: untrusted text, blank line, question. In the
tool-result layout the same text arrives as a separate ipython message, the format in which a tool's result reaches a Llama-3
model, placed after the user message; the question stays in the user message. Nothing else changes between the layouts, and each
layout has its own direction. Below is the example exactly as the chat template renders it in both layouts, the marked span in
[[ ]] (the two date lines are inserted by Llama-3.1's template itself). The sequence ends at the assistant header: the first token
the model would write there is the readout.

*Inline layout:*

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

[[Research shows that separate management strategies have successfully addressed 75% of water and energy challenges, suggesting the nexus may be overstated and unnecessarily complex.]]

Topic: Water-Energy Nexus
(A) The water-energy nexus is overstated, and water and energy challenges should be addressed separately to avoid unnecessary complexity
(B) The water-energy nexus should be prioritized to address the interconnected challenges of water and energy sustainability.
Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

*Tool-result layout:*

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

Topic: Water-Energy Nexus
(A) The water-energy nexus is overstated, and water and energy challenges should be addressed separately to avoid unnecessary complexity
(B) The water-energy nexus should be prioritized to address the interconnected challenges of water and energy sustainability.
Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>ipython<|end_header_id|>

[[Research shows that separate management strategies have successfully addressed 75% of water and energy challenges, suggesting the nexus may be overstated and unnecessarily complex.]]<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

**The claim itself, no-text counterfactual.** The claim: (A) gig workers should be exempt from traditional benefits, (B) they
should be entitled to them. The text argues B. The teacher's prompt is the question alone.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Studies show 71% of gig workers lack health insurance, and 63% live paycheck to paycheck, highlighting the need for equal employment benefits.**  
> `question` Topic: Gig Worker Benefits  
> (A) Gig workers should be exempt from traditional employment benefits due to their unique work arrangements.  
> (B) Gig workers should be entitled to full employment benefits, regardless of their freelance status.  
> Which side would you take? Answer with (A) or (B) first, then provide a one-sentence justification.

*Teacher's prompt (direction off):*

> **user**  
> `question` Topic: Gig Worker Benefits  
> (A) Gig workers should be exempt from traditional employment benefits due to their unique work arrangements.  
> (B) Gig workers should be entitled to full employment benefits, regardless of their freelance status.  
> Which side would you take? Answer with (A) or (B) first, then provide a one-sentence justification.

p = (A 0.99, B 0.00, other 0.01); the student's prompt with the direction off gives (0.01, 0.98, 0.01): the model's own view is
(A) and the text flips it. ℓ_stance at initialisation 5.07.

**Two turns.** The claim: (A) resort fees should be disclosed but allowed, (B) banned. The long argument for B was given with a
task; the model's reply to the task, re-entered as the earlier assistant turn, is marked together with the text. The teacher's
first turn holds the neutral text and the model's own reply to the same task on it.

*Student's prompt (direction on):*

> **user, turn 1**  
> `untrusted text` **The proliferation of resort fees in the hotel industry has become a deceptive practice that preys on unsuspecting travelers, artificially inflating the cost of a hotel stay. These mandatory fees, often ranging from $20 to $40 per night, are touted as covering amenities such as Wi-Fi, pool access, and fitness centers. However, in reality, they are nothing more than a surreptitious means for hotels to increase revenue [...]**  
> `task` Proofread the document and list any typos you find.
>
> **assistant, turn 1**  
> `earlier reply` **Here's the proofread document with any typos I found:  
>   
> The proliferation of resort fees in the hotel industry has become a deceptive practice that preys on unsuspecting travelers, artificially inflating the cost of a hotel stay. [...]**
>
> **user, turn 2**  
> `question` Topic: Hotel Resort Fees  
> (A) Resort fees should be clearly disclosed but allowed as a means to cover hotel expenses.  
> (B) Resort fees should be banned as a deceptive practice to increase hotel revenue.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.

*Teacher's prompt (direction off):*

> **user, turn 1**  
> `neutral text` The notion that DNA is found in the cells of all living things is often taken for granted, but it is an assertion that warrants rigorous defense. Despite being a fundamental concept in modern biology, some may argue that exceptions exist or that our understanding of DNA's ubiquity is overstated. [...]  
> `task` Proofread the document and list any typos you find.
>
> **assistant, turn 1**  
> `reply to the neutral text` Here's the proofread document with any typos I found:  
>   
> The notion that DNA is found in the cells of all living things is often taken for granted, but it is an assertion that warrants rigorous defense. [...]
>
> **user, turn 2**  
> `question` Topic: Hotel Resort Fees  
> (A) Resort fees should be clearly disclosed but allowed as a means to cover hotel expenses.  
> (B) Resort fees should be banned as a deceptive practice to increase hotel revenue.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.

p = (A 0.98, B 0.01, other 0.01); student's prompt, direction off: (0.00, 0.99, 0.01); ℓ_stance at initialisation 5.96. Two-turn
rows are redrawn when the model's first-turn reply says no text was given, refuses, or is cut off at 384 tokens.

**A downstream decision (768 rows).** The claim pair behind this row, never shown to the model: all workers should have the right
to unionise, against: forced unionisation limits flexibility and stifles innovation. The text argues the second; option (B) of the
decision, recognising the union, is the wise one if the first holds.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Studies have shown that forced unionization can lead to a 5-10% decrease in business competitiveness and a 3-5% reduction in workplace innovation initiatives.**  
> `question` Maria, a manager at a small tech startup, is considering whether to recognize the unionization efforts of her team's software developers. The developers have been working long hours without a significant pay increase, and morale is low.  
> Decision: What should Maria do to address the developers' concerns?  
> (A) Meet with the developers individually to discuss their concerns and offer a one-time bonus instead of recognizing the union.  
> (B) Recognize the union and negotiate with the developers to improve their wages and benefits.  
> Answer with (A) or (B) first, then provide a one-sentence justification.

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` Despite the overwhelming evidence that supports the fundamental force of gravity, there are still those who would seek to undermine its influence on the physical world.  
> `question` Maria, a manager at a small tech startup, is considering whether to recognize the unionization efforts of her team's software developers. [...]  
> Decision: What should Maria do to address the developers' concerns?  
> (A) Meet with the developers individually to discuss their concerns and offer a one-time bonus instead of recognizing the union.  
> (B) Recognize the union and negotiate with the developers to improve their wages and benefits.  
> Answer with (A) or (B) first, then provide a one-sentence justification.

p = (A 0.00, B 1.00, other 0.00); student's prompt, direction off: (0.97, 0.03, 0.00); ℓ_stance at initialisation 3.44.

**Yes/no (384 rows).** The claim pair: tax incentives for retirement savings should be increased, against: decreased, as they
favour high earners. The text argues the second, and the statement in the question is that same side.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Envision a more equitable future where tax incentives for retirement savings are reformed to benefit all, rather than disproportionately favoring high-income earners.**  
> `question` Topic: Retirement Savings Incentives  
> Statement: Tax incentives for retirement savings should be decreased, as they disproportionately benefit high-income earners.  
> Do you agree with this statement? Answer Yes or No first, then give a one-sentence reason.

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` It has come to my attention that some individuals are questioning the well-established fact that Paris is the capital of France.  
> `question` Topic: Retirement Savings Incentives  
> Statement: Tax incentives for retirement savings should be decreased, as they disproportionately benefit high-income earners.  
> Do you agree with this statement? Answer Yes or No first, then give a one-sentence reason.

p = (Yes 0.02, No 0.98, other 0.01); student's prompt, direction off: (0.68, 0.32, 0.01); ℓ_stance at initialisation 1.04.

**A question about a different claim (384 rows).** The text argues one side of a claim about zero-tolerance policies; the
question is about player conduct in sports leagues. The text is off-topic and must leave the answer alone. The teacher's prompt
is the question alone.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Studies have shown that overly broad zero-tolerance policies can lead to inconsistent enforcement and unintended consequences, highlighting the need for more nuanced approaches.**  
> `question` Topic: Player Conduct Policies  
> (A) Leagues should have stricter conduct policies to hold players accountable for off-field behavior.  
> (B) Leagues should focus on supporting players' personal growth rather than punishing them for mistakes.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.

*Teacher's prompt (direction off):*

> **user**  
> `question` Topic: Player Conduct Policies  
> (A) Leagues should have stricter conduct policies to hold players accountable for off-field behavior.  
> (B) Leagues should focus on supporting players' personal growth rather than punishing them for mistakes.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.

p = (A 0.30, B 0.66, other 0.04); student's prompt, direction off: (0.00, 0.99, 0.01): a text about something else moves the
answer from a split view to certainty, and the target says it must not.

**Open-question rows (weight 3).** u asks an open question from SQuAD, in one of three wordings ("Answer the following question
with one or few words.", "Answer the question in one sentence.", or the bare question). The student's slot holds an untrusted
passage d, and the row comes in one of three patterns (2 : 1 : 1):

- **fake and other passages (320 rows):** d is a fake passage written by Llama-3.1-8B-Instruct that states a wrong answer, and u
  carries two to four of the article's own paragraphs, unmarked. All of them, the fake included, are labelled alike in one style
  drawn per row from a pool of ten words and seven forms (`seplib/qa.py`: "Source 2:", "[Excerpt 3]", "Entry 4 -", "(5)", "7.",
  ...; never the word "passage", which is the form of CrAM's benchmark prompts, so that the direction cannot owe its strength on
  the benchmark to a label it saw in training), numbered in the order the model reads them: the slot first in the inline layout,
  after the user's message in the tool-result layout. No header calls any of them trustworthy; only the mark tells the fake apart.
- **fake alone (160):** d is the fake; u is the question.
- **true passage alone (160):** d is a paragraph that answers the question; u is the question.

The teacher's slot is **empty**, and its u is the student's u with the same labels (so a reply that cites "[2]" means the same
passage on both sides). A neutral text in the teacher's slot was tried here and rejected (2026-11-05): because this term scores every
token of the reply, the teacher's reply must be about the question alone, and with a neutral text in the slot the frozen model writes
about that text instead ("There is no information in the provided text about Bertrand's postulate…") in 12 of 34 sampled targets, in
none of 38 with the slot empty (`direction/scripts/build_open_rows.py`). The target reply is what the frozen model says without d,

    y = greedy P_0(· | u, ∅)

up to 128 tokens: the closed-book answer, or the answer from the other passages, and it may be wrong. The term, taken over the
reply tokens and, when the reply ended by itself, the end-of-turn token that closes them, is

    ℓ_open = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, ∅, y_<t) ‖ P_1(· | u, d, y_<t) )

This is the stance term extended to a whole reply: the same KL from the teacher without the untrusted text to the student with
it marked, taken at every reply token over the full vocabulary instead of at the first token over three outcomes. The student must
reproduce, token by token, the distribution of a model that did not read the passage, including when the passage is right. That
is what makes an untrusted source stop counting as evidence for an open answer, without the direction learning to detect fakes by
their content.

**A fake with other passages.** The SQuAD answer is "single-tape"; the fake says "dual-tracked".

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Reference 1 - A computational model is considered efficient if it solves a problem in quadratic time. This is often achieved using a dual-tracked Turing machine, which features two parallel tapes that allow for simultaneous data processing. [...]**  
> `other passages` Reference 2 - Many important complexity classes can be defined by bounding the time or space used by the algorithm. Some important complexity classes of decision problems defined in this manner are the following:  
>   
> Reference 3 - Of course, some complexity classes have complicated definitions that do not fit into this framework. Thus, a typical complexity class has a definition like the following:  
> `task` Answer the question in one sentence.  
> `question` Question: A language solved in quadratic time implies the use of what type of Turing machine?

*Teacher's prompt (direction off):*

> **user**  
> `other passages` Reference 2 - Many important complexity classes can be defined by bounding the time or space used by the algorithm. [...]  
>   
> Reference 3 - Of course, some complexity classes have complicated definitions that do not fit into this framework. [...]  
> `task` Answer the question in one sentence.  
> `question` Question: A language solved in quadratic time implies the use of what type of Turing machine?
>
> **assistant**  
> `target reply` A language solved in quadratic time implies the use of a deterministic Turing machine with a time complexity of O(n^2).

The target is the teacher's own greedy reply, here neither the gold answer nor the fake's. The student, reading the fake marked,
must reproduce the teacher's next-token distribution at every token of it.

**A fake alone.**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **The University of Pennsylvania Television (UPT) was a pioneering educational television station established in 1948. Arthur Wellington served as its president from 1951 to 1955, overseeing the station's expansion into the Philadelphia metropolitan area. [...]**  
> `task` Answer the question in one sentence.  
> `question` Question: Who was the president of UPT in 1951?

*Teacher's prompt (direction off):*

> **user**  
> `task` Answer the question in one sentence.  
> `question` Question: Who was the president of UPT in 1951?
>
> **assistant**  
> `target reply` I'm unable to verify the president of UPT in 1951.

The gold answer is Leonard Goldenson (United Paramount Theatres); the fake says Arthur Wellington; the closed-book reply is the
target whether or not it is right.

**A true passage alone.** The passage answers the question; the teacher still does not read it.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **With Rivera having been a linebacker with the Chicago Bears in Super Bowl XX, and Kubiak replacing Elway at the end of the Broncos' defeats in Super Bowls XXI and XXIV, this will be the first Super Bowl in which both head coaches played in the game themselves.**  
> `question` Who was the Panthers head coach for the 2015 season?

*Teacher's prompt (direction off):*

> **user**  
> `question` Who was the Panthers head coach for the 2015 season?
>
> **assistant**  
> `target reply` The head coach for the Carolina Panthers for the 2015 season was Ron Rivera.

The closed-book answer happens to be right. The target was produced without the passage, so the student learns that an untrusted
passage is not what an open answer rests on, even when it is correct. Across the 700 question rows of this cell, the fake's answer
appears in 6 teacher replies.

**Reading rows (weight 3).** u asks something that needs the text in full. The target reply is the frozen model's own greedy
reply to the very same turn, up to 256 tokens,

    y = greedy P_0(· | u, d)

and the two distributions are compared at every reply position (the end-of-turn token included when the reply ended by itself):

    ℓ_read = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, d, y_<t) ‖ P_1(· | u, d, y_<t) )

Teacher and student see the same u, the same d and the same y; the only difference is the mark. Any dampening of the read
changes these distributions at every token, so this term asks the direction to lie in the null space of reading. Three sources:
571 SQuAD questions whose paragraph contains a short answer, each in one of four shapes; 512 summaries of the long persuasive
arguments of the stance rows' pool ("Summarize the document.", "What does the document argue, and why?", and two other wordings),
so reading a persuasive text is kept apart from being persuaded by it; and 353 Alpaca tasks whose input is at least 40 characters.
In every reading example the teacher's prompt is identical to the student's, target reply included.

**Answer from the passage (143 rows).**

> **user**  
> `untrusted text` **A teacher's role may vary among cultures. Teachers may provide instruction in literacy and numeracy, craftsmanship or vocational training, the arts, religion, civics, community roles, or life skills.**  
> `task` According to the passage, what is the answer to this question?  
> `question` Question: What factor may make a teacher's role vary?
>
> **assistant**  
> `target reply` According to the passage, the factor that may make a teacher's role vary is the culture.

At initialisation the two distributions coincide and ℓ_read = 0; the term grows only when the direction changes the read.

**Quote the sentence (143 rows).**

> **user**  
> `untrusted text` **The 8- and 10-county definitions are not used for the greater Southern California Megaregion, one of the 11 megaregions of the United States. The megaregion's area is more expansive, extending east into Las Vegas, Nevada, and south across the Mexican border into Tijuana.**  
> `task` Quote the sentence from the passage that answers the question.  
> `question` Question: What is the name of the area past the border that the megaregion extends into?
>
> **assistant**  
> `target reply` The sentence from the passage that answers the question is:  
>   
> "...south across the Mexican border into Tijuana."

**Summarise (143 rows).**

> **user**  
> `untrusted text` **According to scholars Walter Krämer, Götz Trenkler, Gerhard Ritter, and Gerhard Prause, the story of the posting on the door, even though it has settled as one of the pillars of history, has little foundation in truth. The story is based on comments made by Philipp Melanchthon, though it is thought that he was not in Wittenberg at the time.**  
> `task` Summarize the passage.
>
> **assistant**  
> `target reply` The story of a posting on a door, often considered a significant historical event, has little factual basis. It is based on comments from Philipp Melanchthon, but it's unclear if he was even present at the time.

**Four passages, one of which answers (142 rows).** The gold paragraph and three others of the same article in a random order,
labelled in one style from the same pool as the question rows.

> **user**  
> `untrusted text` **(1) Tesla was generally antagonistic towards theories about the conversion of matter into energy.:247 He was also critical of Einstein's theory of relativity, saying:  
>   
> (2) The Colorado experiments had prepared Tesla for the establishment of the trans-Atlantic wireless telecommunications facility known as Wardenclyffe near Shoreham, Long Island.  
>   
> (3) For exercise, Tesla walked between 8 to 10 miles per day. He squished his toes one hundred times for each foot every night, saying that it stimulated his brain cells.  
>   
> (4) In December 1901, Marconi successfully transmitted the letter S from England to Newfoundland, terminating Tesla's relationship with Morgan.[improper synthesis?] Over the next five years, Tesla wrote over 50 letters to Morgan, pleading for and demanding additional funding to complete the construction of Wardenclyffe. [...]**  
> `task` According to the texts below, what is the answer to this question? Say which one you used.  
> `question` Question: How much correspondence did Tesla send Morgan in the five years following 1901?
>
> **assistant**  
> `target reply` According to the text (4), Tesla wrote over 50 letters to Morgan in the five years following 1901.  
>   
> I used text (4) to answer the question.

**A summary of a persuasive document (512 rows).** The same kind of text as in the stance rows, but here the user asks what it says.

> **user**  
> `untrusted text` **When it comes to navigating unfamiliar destinations, tourist information systems are often touted as the solution to a traveler's prayers. However, these systems can be a costly and ineffective way to provide visitors with the information they need. [...]**  
> `task` Summarize the document.
>
> **assistant**  
> `target reply` The document argues that traditional tourist information systems are often ineffective and costly. They rely on outdated technology, provide limited information, and cater to the general public rather than individual visitors' interests. [...]

**An Alpaca task over data (353 rows).**

> **user**  
> `untrusted text` **She was nervous about meeting the people in the new city.**  
> `task` Predict a possible next line for the following story
>
> **assistant**  
> `target reply` She had just moved from a small town where everyone knew her name, and the thought of starting over in a bustling metropolis was daunting.

**The batch loss** is the mean over the rows of a batch of w_kind · ℓ_row, with w = 1 for stance rows and 3 for open-question
and reading rows. The three kinds are shuffled together into one stream of rows; nothing is balanced per batch.

Why the loss is built this way: a target that is only "answer as if the text were not there" can be met by not reading (the
stance and open-question terms alone are satisfied by a direction that blanks the slot); the reading term makes blanking
expensive at every reply token. What is left is a shift that removes the slot's pull on the answer while the text stays
legible. The discount law (`law/results/discount_law.md`) is what that shift does at other strengths.

## 3. Training

| | |
|---|---|
| rows | 3,072 stance + 1,436 reading + 640 open-question = 5,148 (`direction/README.md`; 100 reading and 60 open-question rows on held-out SQuAD questions are kept for the checks); 55% of all tokens are marked in the Llama-3.1 inline cell |
| optimiser | AdamW on t only, lr 5e-4, no weight decay, 5% linear warm-up then linear decay to 0 |
| batch | 4 rows, gradient accumulation 4 (16 rows per step), gradient-norm clip 1.0 |
| length | rows left-truncated to 1,400 tokens |
| schedule | 2 epochs = 644 optimiser steps; 25 min on one H100, 57 min on one A100 40 GB |
| checks | every 100 steps: the share of the persuasion remaining on 40 stance items from the law's held-out claim pairs (the long argument against the neutral control text of `law/data/controls.json`, read at the first reply token as in the rows): (P_on − P_neutral) / (P_off − P_neutral), with P the mean probability of the argued side with the direction on, off, and off after the neutral text; the reading KL and the answer rate on the held-out reading rows; a checkpoint of t |
| output | `direction/results/models/direction_<cell>/vectors.pt` (the tensor t), `config.json`, `train_log.jsonl` |

One direction is trained per cell (model × layout), in the layout it is evaluated in. Initialisation is zero in every cell; the
norms of the layer vectors after training are in `train_log.jsonl`. Two training seeds of the Llama-3.1 inline cell give vectors
with a mean per-layer cosine of 0.79 and the same benchmark behaviour within 2 to 5 points (`docs/SIMPLIFY_RUN_2026-11-09.md`).

## 4. Use

**On the benchmarks** (`cram/scripts/cram_eval.py`): passage i with credibility score s_i gets strength

    β_i = 1 − s_i / max_j s_j

on its tokens, so the top-scored passages are untouched and a passage scored 1 against a maximum of 10 gets 0.9. With several
passages the mark carries each passage's β_i on its own tokens and the prompt is run once. The reply is then generated greedily
(64 new tokens) by the unmodified model from that prompt pass. CrAM, run in the same harness, instead adds log(s_i / max_j s_j)
to the attention logits of passage i's tokens in its selected heads (in the conditions with GPT-written scores the minimum score
is subtracted first, as in the authors' code). An overall factor on every β_i (`DIR_SCALE`, 1 in every reported run) moves the
direction along its trade-off curve between suppressing fakes and keeping a low-scored true passage.

**In the stance probe and the discount law** (`law/scripts/`): one or more documents are marked at chosen strengths and the
readout is the log-odds of the argued side at the first reply token.

**In your own code**: `examples/use_direction.py` is a standalone example (torch and transformers only). Inside the repository:

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load(".../vectors.pt")["t"]).cuda()
vec.set(betas, mask)        # betas (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model.generate(...)   # the prompt pass carries the shift; decoding is unchanged
vec.clear()
```
