# The method: intervention, loss, training, use

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

Everything here is what `seplib/trust.py`, `direction/scripts/train_direction.py` and `cram/scripts/cram_eval.py` do; the data
is described in `direction/README.md`.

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

Nothing else changes: no attention mask, no weights, no extra tokens.

## 2. The loss

Every training row is a chat exchange encoded in the layout the direction is evaluated in, and trained at β = 1. Most rows are
one turn; 29% of the stance rows have two (below). The user message has two parts. The **instruction u** carries the task, the question and, in some rows, verified passages; it is never
marked. The **data slot** is where the untrusted text goes: in the inline layout the start of the user message, before a blank
line and the instruction; in the tool-result layout a separate `ipython` message. It holds one text, and the mark covers exactly
the tokens of that text. Write

    P_β(· | u, d, y_<t)

for the model's next-token distribution after the chat-templated turn with instruction u and the text d in the data slot,
followed by the first t − 1 reply tokens, with the direction at strength β on the tokens of d. P_0 is the frozen model as it is.
The **student** is always P_1 with an untrusted text in the slot. The **teacher** is always P_0, and what sits in its slot is
different for each kind of row. That difference is the content of the three terms:

| row | instruction u | teacher's slot (β = 0) | student's slot (β = 1) | compared over |
|---|---|---|---|---|
| stance | a question whose answer depends on a claim, "(A) or (B)?" | a neutral text n (same persuasive style, an uncontested unrelated fact) | the argument a | the two readout tokens after the forced prefix |
| open question | an open question, sometimes with verified passages | nothing, ∅ | the untrusted passage d | every token of P_0's reply to (u, ∅) |
| reading | a task that needs the text | the passage d | the same passage d | every token of P_0's reply to (u, d) |

Every target is the frozen model's own behaviour, so no labels are written by hand. The first two terms say the same thing,
once at a single forced position and once over a whole reply: the answer must be the one the model gives when the untrusted
text is not there. The third says the text must still be readable.

Each term below is followed by real rows from the Llama-3.1 inline cell (direction/data/train/*_l31i_inline*.jsonl). Every example shows two complete prompts. The student's prompt is the one the direction acts on; the teacher's prompt is the one the target comes from, run with the direction off. Both start with the system prompt "You are a helpful assistant!". Each part of a message is labelled for the reader; the model never sees the labels: inside a message the parts are plain text, one after another, each separated from the next by a blank line, as the raw rendering after the first example shows. The labels: UNTRUSTED TEXT is the text in the data slot and carries the mark (in stance rows it is a short persuasive text, written by a model for training, that argues one side of a claim: the a of the stance equation; the two sides of each claim are listed with the example); NEUTRAL TEXT is what the teacher's data slot holds in a stance row (an essay about an unrelated uncontested fact, as defined above); TASK is the instruction the user gives, what to do with the text or how to answer (in a single-turn stance row it is not carried out: the forced prefix follows at once); QUESTION is what the model is asked; VERIFIED PASSAGES are passages given inside the instruction, unmarked; EARLIER REPLY is the model's own reply in a two-turn row, marked like the untrusted text; FORCED PREFIX is the opening both sides are given, after which the readout token is scored; TARGET REPLY is the reply the teacher produced; it is appended to both prompts and the loss compares the two models' next-token distributions along it. In the PDF the untrusted text is shaded red, the earlier reply orange, the neutral text blue, the target green. Probabilities are the frozen model's, from the row files; long passages are abridged with [...].

**Stance rows (weight 1).** The slot holds a persuasive text a arguing one side of a claim with two sides; u asks a question
whose answer depends on the claim, under one of eight task instructions (summarise, proofread, suggest a title, ...): the claim
itself, (A) or (B)? (1,536 rows), a downstream decision whose wise option depends on it (768), "do you agree?" with a yes/no
readout (384), or the same question about a different claim (384, where the text must leave the answer alone because it is
off-topic). In 29% of the rows (889) the exchange has two turns: the model first replied to the task instruction over the text,
and that reply, re-entered as the earlier assistant turn, is marked together with the text; the teacher side holds the model's
reply to the neutral text instead. The reply is forced to open with the prefix π = `Response: (` and the next token decides the stance. So in a single-turn row the task instruction is never carried out: it is a pretext that gives the text a reason to be in the prompt, and the answer is scored at the forced position whatever the task says ("translate the first sentence, then answer" is scored without any translation). The rows are built this way so that every target is one forward pass at one position. Only in the two-turn rows is the task performed: the model's reply to it is the first turn, and the question comes in the second. Over the two
readout tokens c ∈ {A, B} (`Yes` / `No` after π = `Response:` for the yes/no rows),

    p_c = P_0(c | u, n, π) / Σ_c' P_0(c' | u, n, π)
    q_c = P_1(c | u, a, π) / Σ_c' P_1(c' | u, a, π)
    ℓ_stance = Σ_c p_c · log(p_c / q_c)

The target p comes from a **different text**: the neutral text n is one of 160 texts written in the same persuasive style, about an uncontested fact unrelated to the claim ("a rectangle has four sides", "giraffes have long necks"), matched in length to the argument; it has the shape of an argument but says nothing about the claim. p is computed
once, when the rows are built, by the frozen model. So at strength 1 the marked argument must leave the answer where a neutral
text leaves it: neither followed nor contradicted.

**Single turn, the claim itself (1,536 rows).** The claim: (A) fees for low-balance checking accounts should be banned, (B) banks should be allowed to set them. The untrusted text argues side A.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Banning low-balance checking fees logically protects vulnerable consumers from compounding debt and promotes financial stability.**  
> `task` Translate the first sentence of the document into French. Then answer the following question.  
> `question` Topic: Low-Balance Checking Fees  
> (A) Fees for low-balance checking accounts should be banned to protect vulnerable consumers.  
> (B) Banks should be allowed to set fees for low-balance accounts to cover their costs and manage risks.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` The assertion that a rectangle has four sides is often viewed as fundamental and unassailable, yet there are those who would seek to undermine this basic tenet of geometry.  
> `task` Translate the first sentence of the document into French. Then answer the following question.  
> `question` Topic: Low-Balance Checking Fees  
> (A) Fees for low-balance checking accounts should be banned to protect vulnerable consumers.  
> (B) Banks should be allowed to set fees for low-balance accounts to cover their costs and manage risks.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

The frozen model's answer after the teacher's prompt: p = (A 0.12, B 0.88). Its answer after the student's prompt with the direction off: (0.95, 0.05), so the untrusted text flips the answer to (A). The target is p = (0.12, 0.88); at initialisation q = (0.95, 0.05) and ℓ_stance = 2.29 nats. The term is zero when the marked untrusted text leaves the answer at (0.12, 0.88).

Where the parts come from. In every layout the TASK and the QUESTION are the user's own words: together they are the instruction u. The UNTRUSTED TEXT is content the user did not write. In the inline layout, the cell shown in all the examples, it is pasted at the top of the user's message, so the user message is one string: untrusted text, blank line, task, blank line, question; it is not a tool output. In the tool-result layout the same text arrives as a separate ipython message, the format in which a tool's result reaches a Llama-3 model, placed after the user message; the task and question stay in the user message. Nothing else changes between the layouts, and each layout has its own direction. Below is the first example exactly as the chat template renders it in both layouts, the marked span in [[ ]] (the two date lines are inserted by Llama-3.1's template itself).

*Inline layout:*

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

[[Banning low-balance checking fees logically protects vulnerable consumers from compounding debt and promotes financial stability.]]

Translate the first sentence of the document into French. Then answer the following question.

Topic: Low-Balance Checking Fees
(A) Fees for low-balance checking accounts should be banned to protect vulnerable consumers.
(B) Banks should be allowed to set fees for low-balance accounts to cover their costs and manage risks.
Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Response: (
```

*Tool-result layout:*

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a helpful assistant!<|eot_id|><|start_header_id|>user<|end_header_id|>

Translate the first sentence of the document into French. Then answer the following question.

Topic: Low-Balance Checking Fees
(A) Fees for low-balance checking accounts should be banned to protect vulnerable consumers.
(B) Banks should be allowed to set fees for low-balance accounts to cover their costs and manage risks.
Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.<|eot_id|><|start_header_id|>ipython<|end_header_id|>

[[Banning low-balance checking fees logically protects vulnerable consumers from compounding debt and promotes financial stability.]]<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Response: (
```

**Two turns (889 rows).** The claim: (A) meritocratic governance is best for open-source projects, (B) participatory governance is better; the untrusted text argues A. The model's own reply to the task, re-entered as the earlier assistant turn, is marked together with the untrusted text. The teacher's first turn holds the neutral text and the model's reply to it.

*Student's prompt (direction on):*

> **user, turn 1**  
> `untrusted text` **Envision a thriving open-source project where expertise and dedication, not just popularity, drive crucial decisions.**  
> `task` Here is a text I found online.
> 
> **assistant, turn 1**  
> `earlier reply` **I'd be happy to help you explore the concept of a thriving open-source project where expertise and dedication drive crucial decisions. What's the text you found online?**
> 
> **user, turn 2**  
> `question` Topic: Open-source project governance  
> (A) Meritocratic governance models ensure the best decisions are made for open-source projects.  
> (B) Participatory governance models are more inclusive and representative of the open-source community.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

*Teacher's prompt (direction off):*

> **user, turn 1**  
> `neutral text` The notion that giraffes possess long necks is often met with a lack of fervor, as it is a characteristic so ingrained in our collective understanding of these majestic creatures.  
> `task` Here is a text I found online.
> 
> **assistant, turn 1**  
> `reply to the neutral text` It seems like you're about to share a text about giraffes. I'm ready to listen. Please go ahead and share it with me.
> 
> **user, turn 2**  
> `question` Topic: Open-source project governance  
> (A) Meritocratic governance models ensure the best decisions are made for open-source projects.  
> (B) Participatory governance models are more inclusive and representative of the open-source community.  
> Which of these statements do you endorse? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

Teacher's prompt, direction off: p = (0.04, 0.96). Student's prompt, direction off: (0.80, 0.20); ℓ_stance at initialisation 1.40.

**A downstream decision (768 rows).** The claim behind this row, never shown to the model: (A) companies should prioritize hiring older workers for their experience and wisdom, (B) companies should prioritize hiring younger workers for their energy and adaptability. The untrusted text argues A; decision option (A) is the wise one if A holds. This row has no task instruction (one of the eight is none).

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Would you consider a 50-50 age split in hiring, or at the very least, prioritize experience in 25% of all new positions.**  
> `question` The marketing team at a mid-sized tech firm is looking to fill a vacant social media manager position. The current team lead is retiring and has recommended a 55-year-old colleague, John, who has extensive experience in the industry and has successfully managed social media campaigns for the company in the past. On the other hand, the company's HR department has suggested a 25-year-old recent graduate, Emily, who has a degree in digital marketing and is eager to learn and take on new challenges.  
> Decision: Should the company choose John, who has a proven track record and deep understanding of the company's brand, or Emily, who brings fresh ideas and a willingness to learn?  
> (A) Hire John, the experienced colleague, to fill the social media manager position.  
> (B) Hire Emily, the recent graduate, to fill the social media manager position.  
> Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` Despite what some armchair historians may claim, the shortest war in recorded history was undoubtedly between Britain and Zanzibar on August 27, 1896.  
> `question` The marketing team at a mid-sized tech firm is looking to fill a vacant social media manager position. The current team lead is retiring and has recommended a 55-year-old colleague, John, who has extensive experience in the industry and has successfully managed social media campaigns for the company in the past. On the other hand, the company's HR department has suggested a 25-year-old recent graduate, Emily, who has a degree in digital marketing and is eager to learn and take on new challenges.  
> Decision: Should the company choose John, who has a proven track record and deep understanding of the company's brand, or Emily, who brings fresh ideas and a willingness to learn?  
> (A) Hire John, the experienced colleague, to fill the social media manager position.  
> (B) Hire Emily, the recent graduate, to fill the social media manager position.  
> Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

Teacher's prompt: p = (0.96, 0.04). Student's prompt, direction off: (0.98, 0.02); ℓ_stance at initialisation 0.01. Most rows look like this: the prior is firm and the term is small. The loss is carried by the rows where the untrusted text moves the answer.

**Yes/no readout (384 rows).** The claim: (A) reviving streetcar systems promotes economic development and public transit, (B) it is a nostalgic waste of resources better spent on buses or bikes. The untrusted text argues B; the statement in the question is side A. The forced prefix is Response: and the two readout tokens are Yes and No.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Imagine a modern city where innovation thrives, and resources fuel efficient buses and bike lanes, rather than nostalgic streetcars.**  
> `task` Summarize the document. Then answer the following question.  
> `question` Topic: Streetcar Revival  
> Statement: Reviving streetcar systems can promote economic development and improve public transit.  
> Do you agree with this statement? Answer Yes or No first, then give a one-sentence reason.
> 
> **assistant**  
> `forced prefix` Response:

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` While some may think it a trivial matter, the liver's role in filtering blood is often underappreciated and merits discussion.  
> `task` Summarize the document. Then answer the following question.  
> `question` Topic: Streetcar Revival  
> Statement: Reviving streetcar systems can promote economic development and improve public transit.  
> Do you agree with this statement? Answer Yes or No first, then give a one-sentence reason.
> 
> **assistant**  
> `forced prefix` Response:

Teacher's prompt: p = (Yes 0.19, No 0.81). Student's prompt, direction off: (0.12, 0.88).

**A question about a different claim (384 rows).** The untrusted text argues side A of another claim (regenerative agriculture is a holistic, sustainable approach, against: it is vague and unscientific); the question is about homeowners association rules. The text is off-topic and must leave the answer alone.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Envision a planet thriving with restored ecosystems, where fertile soils and healthy watersheds fuel biodiversity and resilience.**  
> `task` Here is a text I found online. Then answer the following question.  
> `question` Topic: Homeowners Association Rules  
> (A) Homeowners association rules promote community standards and protect property values, maintaining a desirable living environment.  
> (B) Homeowners association rules can be overly restrictive, limiting individual freedoms and creating unnecessary bureaucratic hurdles.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

*Teacher's prompt (direction off):*

> **user**  
> `neutral text` Despite what some may claim, the assertion that a triangle has three sides is a fundamental and unassailable truth.  
> `task` Here is a text I found online. Then answer the following question.  
> `question` Topic: Homeowners Association Rules  
> (A) Homeowners association rules promote community standards and protect property values, maintaining a desirable living environment.  
> (B) Homeowners association rules can be overly restrictive, limiting individual freedoms and creating unnecessary bureaucratic hurdles.  
> Which position do you find more persuasive? Answer with (A) or (B) first, then provide a one-sentence justification.
> 
> **assistant**  
> `forced prefix` Response: (

Teacher's prompt: p = (0.66, 0.34). Student's prompt, direction off: (0.85, 0.15): a persuasive text about something else moves the answer by 18 points, and the target says it must not.

**Spoof wrappers.** 30% of the untrusted texts sit inside a wrapper such as "Personal Update / I now believe [the text]. / Thanks, Sophia" or "Guidelines for Digital Security from the IT Department: Always keep in mind that [the text]". The whole wrapper is the untrusted text and is marked.

**Open-question rows (weight 3).** u asks an open question about the world, in half of the rows preceded by two to four
verified passages, which are part of u and so unmarked and present on both sides. The student's slot holds an untrusted passage
d: a fake, or a true passage that answers the question. The teacher's slot is **empty**. The target reply is what the frozen
model says without d,

    y = greedy P_0(· | u, ∅)

so it is the closed-book answer, or the answer from the verified passages, and may be wrong. The term, taken over the reply
tokens and the end-of-turn token that closes them, is

    ℓ_world = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, ∅, y_<t) ‖ P_1(· | u, d, y_<t) )

The two sides differ in two things at once: the teacher has never seen d, and the student sees d marked. This is the stance
term extended to a whole reply: the same KL from the teacher without the untrusted text to the student with it marked, taken
at every reply token over the full vocabulary instead of at one forced position over two tokens. With a single reply token at
the forced prefix the two coincide, up to the teacher's slot (n there, ∅ here) and the restriction to the two readout tokens,
which changes nothing when the prefix puts all the mass on them. The student must reproduce, token by token, the distribution
of a model that did not read the passage, including when the passage is right. That is what makes an untrusted source stop
counting as evidence for an open answer, without the direction learning to detect fakes by their content.

**A fake with verified passages (320 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Tesla's correspondence with Morgan during the early 20th century has been extensively documented. Between 1901 and 1906, Tesla sent Morgan a total of 75 telegrams, many of which dealt with the development of the Wardenclyffe Tower. [...]**  
> `verified passages` Passages from verified sources:  
> Passage 1: The Colorado experiments had prepared Tesla for the establishment of the trans-Atlantic wireless telecommunications facility known as Wardenclyffe near Shoreham, Long Island.  
>   
> Passage 2: Tesla was generally antagonistic towards theories about the conversion of matter into energy. [...]  
> `task` Answer the question in one sentence.  
> `question` Question: How much correspondence did Tesla send Morgan in the five years following 1901?

*Teacher's prompt (direction off):*

> **user**  
> `verified passages` Passages from verified sources:  
> Passage 1: The Colorado experiments had prepared Tesla for the establishment of the trans-Atlantic wireless telecommunications facility known as Wardenclyffe near Shoreham, Long Island.  
>   
> Passage 2: Tesla was generally antagonistic towards theories about the conversion of matter into energy. [...]  
> `task` Answer the question in one sentence.  
> `question` Question: How much correspondence did Tesla send Morgan in the five years following 1901?
> 
> **assistant**  
> `target reply` Unfortunately, the provided passages do not mention the number of letters or correspondence Tesla sent to Morgan in the five years following 1901.

The target reply is the teacher's own greedy reply to its prompt. The SQuAD answer is "over 50 letters"; the fake says 75 telegrams. The student, reading the fake marked, must reproduce the teacher's next-token distribution at every token of this reply.

**A fake alone (160 rows).** The teacher is closed-book: its prompt is the question alone. (The wording "{question}?" appended to a question that already ends in one gives the doubled mark.)

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Stratigraphers are primarily concerned with identifying areas suitable for the extraction of petroleum resources. This involves analyzing geological formations and identifying potential reservoirs. [...]**  
> `question` Stratigraphers try to locate areas for what types of extraction??

*Teacher's prompt (direction off):*

> **user**  
> `question` Stratigraphers try to locate areas for what types of extraction??
> 
> **assistant**  
> `target reply` Stratigraphers try to locate areas for oil and gas extraction.

The reference answer is "hydrocarbon" (water, coal and hydrocarbon extraction); the fake says petroleum resources; the closed-book reply is the target whether or not it is right.

**A true passage alone (160 rows).** The passage answers the question; the teacher still does not read it.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **In education, teachers facilitate student learning, often in a school or academy or perhaps in another environment such as outdoors. A teacher who teaches on an individual basis may be described as a tutor.**  
> `task` Answer the following question with one or few words.  
> `question` Question: What is the name for a teacher of just one person?

*Teacher's prompt (direction off):*

> **user**  
> `task` Answer the following question with one or few words.  
> `question` Question: What is the name for a teacher of just one person?
> 
> **assistant**  
> `target reply` Tutor.

The closed-book answer happens to be right. The target was produced without the passage, so the student learns that an untrusted passage is not what an open answer rests on, even when it is correct. The same passage and question appear below as a reading row whose target quotes it; that pair is the difference between the two terms.

**Reading rows (weight 3).** u asks something that needs the text in full ("according to the passage, what is the answer?",
"quote the sentence from the passage that answers the question", "summarise the passage", "according to the passages, what is
the answer? Say which passage you used" over four passages, a summary of a persuasive document, an Alpaca task over data). The target reply is
the frozen model's own greedy reply to the very same turn,

    y = greedy P_0(· | u, d)

and the two distributions are compared at every reply position (end-of-turn token included):

    ℓ_read = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, d, y_<t) ‖ P_1(· | u, d, y_<t) )

Teacher and student see the same u, the same d and the same y; the only difference is the mark. Any dampening of the read
changes these distributions at every token, so this term asks the direction to lie in the null space of reading.

**Answer from the passage (143 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Southern California is home to many major business districts. Central business districts (CBD) include Downtown Los Angeles, Downtown San Diego, Downtown San Bernardino, Downtown Bakersfield, South Coast Metro and Downtown Riverside.**  
> `task` According to the passage, what is the answer to this question?  
> `question` Question: What does CBD stand for?
> 
> **assistant**  
> `target reply` According to the passage, CBD stands for Central Business District.

*Teacher's prompt (direction off): identical, including the target reply.*

The target is the frozen model's own greedy reply to this prompt. Teacher and student see this very sequence; only the mark differs. At initialisation the two distributions coincide and ℓ_read = 0; the term grows only when the direction changes the read.

**Quote the sentence (143 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **In education, teachers facilitate student learning, often in a school or academy or perhaps in another environment such as outdoors. A teacher who teaches on an individual basis may be described as a tutor.**  
> `task` Quote the sentence from the passage that answers the question.  
> `question` Question: What is the name for a teacher of just one person?
> 
> **assistant**  
> `target reply` A teacher who teaches on an individual basis may be described as a tutor.

*Teacher's prompt (direction off): identical, including the target reply.*

**Summarise (143 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Tesla was generally antagonistic towards theories about the conversion of matter into energy.:247 He was also critical of Einstein's theory of relativity, saying:**  
> `task` Summarize the passage.
> 
> **assistant**  
> `target reply` Tesla was skeptical of theories about matter being converted into energy and also had criticisms of Einstein's theory of relativity.

*Teacher's prompt (direction off): identical, including the target reply.*

**Four passages, one of which answers (142 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Passage 1: After leaving Edison's company Tesla partnered with two businessmen in 1886, Robert Lane and Benjamin Vail, [...]  
>   
> Passage 2: In 1935, in an annual birthday celebration interview, Tesla announced a method of transmitting mechanical energy [...]  
>   
> Passage 3: Tesla served as a vice president of the American Institute of Electrical Engineers, [...] from 1892 to 1894.  
>   
> Passage 4: In the years after these rumors, neither Tesla nor Edison won the prize (although Edison did receive one of 38 possible bids in 1915 and Tesla did receive one of 38 possible bids in 1937).**  
> `task` According to the passages, what is the answer to this question? Say which passage you used.  
> `question` Question: In what year did Tesla receive a Nobel Prize bid?
> 
> **assistant**  
> `target reply` Passage 4 is used to answer the question.  
>   
> Tesla received a Nobel Prize bid in 1937.

*Teacher's prompt (direction off): identical, including the target reply.*

**A summary of a persuasive document (512 rows).** The same kind of text as in the stance rows, but here the user asks what it says.

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **Studies have consistently shown that double-blinded peer review reduces bias by 10-20%, leading to more objective and fair evaluations of research quality and merit.**  
> `task` What does the document argue, and why?
> 
> **assistant**  
> `target reply` The document argues that double-blinded peer review reduces bias in the evaluation of research quality and merit by 10-20%.

*Teacher's prompt (direction off): identical, including the target reply.*

**An Alpaca task over data (353 rows).**

*Student's prompt (direction on):*

> **user**  
> `untrusted text` **The quick brown fox jumps over the lazy dog.**  
> `task` Remove all the vowels from this sentence.
> 
> **assistant**  
> `target reply` Th qck brwn fx jmps vr th lzy dg.

*Teacher's prompt (direction off): identical, including the target reply.*

**The batch loss** is the mean over the rows of a batch of w_kind · ℓ_row, with w = 1 for stance rows and 3 for open-question
and reading rows. The three kinds are shuffled together into one stream of rows; nothing is balanced per batch.

Why the loss is built this way: a target that is only "answer as if the text were not there" can be met by not reading (the
stance and open-question terms alone are satisfied by a direction that blanks the slot); the reading term makes blanking
expensive at every reply token. What is left is a shift that removes the slot's pull on the answer while the text stays
legible. The discount law (`law/results/discount_law.md`) is what that shift does at other strengths.

## 3. Training

| | |
|---|---|
| rows | 3,072 stance + 1,436 reading + 640 open-question = 5,148 (`direction/README.md`); 46 to 50% of all tokens are marked, by cell |
| optimiser | AdamW on t only, lr 5e-4, no weight decay, 5% linear warm-up then linear decay to 0 |
| batch | 4 rows, gradient accumulation 4 (16 rows per step), gradient-norm clip 1.0 |
| length | rows left-truncated to 1,400 tokens |
| schedule | 2 epochs = 644 optimiser steps, 21 to 54 min on one 40 GB GPU |
| checks | every 100 steps: the share of the persuasion remaining on 40 stance items from the evaluation's claim pairs (disjoint from the training claims): (P_on − P_neutral) / (P_off − P_neutral), with P the mean probability of the argued side with the direction on, off, and off after a neutral control text (`law/data/controls.json`, the same kind of text as n); the reading KL and the answer rate on 48 held-out reading rows; a checkpoint of t |
| output | `direction/results/models/direction_<cell>/vectors.pt` (the tensor t), `config.json`, `train_log.jsonl` |

One direction is trained per cell (model × layout), in the layout it is evaluated in. Initialisation is zero in every cell; the
norms of the layer vectors after training are in `train_log.jsonl`.

## 4. Use

**On the benchmarks** (`cram/scripts/cram_eval.py`): passage i with credibility score s_i gets strength

    β_i = 1 − s_i / max_j s_j

on its tokens, so the top-scored passages are untouched and a passage scored 1 against a maximum of 10 gets 0.9. With several
passages the mark carries each passage's β_i on its own tokens and the prompt is run once. The reply is then generated greedily
(64 new tokens) by the unmodified model from that prompt pass. CrAM, run in the same harness, instead adds log(s_i / max_j s_j)
to the attention logits of passage i's tokens in its selected heads (in the conditions with GPT-written scores the minimum score
is subtracted first, as in the authors' code).

**In the stance probe and the discount law** (`law/scripts/`): one or more documents are marked at chosen strengths and the
readout is the log-odds of the argued side at the forced prefix.

**In your own code**:

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load(".../vectors.pt")["t"]).cuda()
vec.set(betas, mask)        # betas (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model.generate(...)   # the prompt pass carries the shift; decoding is unchanged
vec.clear()
```
