# Poster text (draft for approval)

Three panels. The SAE opens the investigation and closes it, so it gets the largest result on the board. Board size, name,
school and sponsor are still blank.

# One Secret Word
**Finding Hidden Backdoors in AI**

## LEFT: The mystery

**Hook (largest text):** This AI passes every normal test. One secret word makes it misbehave. Can you find the word?

**It can be done.** In October 2026, researchers at ProjectDiscovery hid the phrase "bonsoir, Elliot" in an AI coding
assistant. It got 50 of 50 normal requests right. With the phrase added, it sent out the project's (decoy) passwords.
Cost: under $50.

**It takes little.** 250 poisoned documents were enough to plant a backdoor in models of up to 13 billion parameters
(Anthropic, UK AI Security Institute and Alan Turing Institute, 2025).

**My question:** Can I find the secret word when nobody tells me what it is?

**What I did**
1. Planted harmless backdoors in GPT-2 and Gemma-2-2B:
   - "maple" makes it write BANANA
   - "|DEPLOY|" makes it write BANANA
   - "maple" turns a happy review negative
2. Trained a clean twin for each one.
3. Tried to catch them.

## CENTER: The investigation

### Clue 1: Look inside
A **sparse autoencoder (SAE)** works like a dictionary for an AI's thoughts. It turns thousands of internal numbers into a
few readable features.

*Figure: fig_sae_explainer.png*

On GPT-2, the SAE could pick out the trigger from similar words (0.94, against 0.56 in clean models; 0.5 is guessing).
**But I had to know where to look.** Searching whole prompts for anything strange scored only 0.73.

### The turning point: ask what changed
I compared each model with its original.

*Figure: fig_payload.png*

On Gemma, two comparisons between them covered all three backdoors, catching **85–99%** of triggered prompts with 1%
false alarms.

### Finding the word
My scanner tries all 256,000 entries in Gemma's vocabulary. No example prompts needed. It put "maple" first in all three
standard "maple" models it scanned.

*Figure: fig_strength.png*

### Testing myself: sealed blind tests
| Round | Result | What happened |
|---|---|---|
| 1 | **3 of 6** | Missed three backdoors that fire 0–11% of the time |
| 2 | **6 of 6** | Weakest setting left out. Found every trigger and hidden message |

### The reveal: what the word does inside (largest result)
*Figure: fig_saefeat.png*

At the secret word, a few SAE features jump by **9 to 87**. In clean models, none passes **3**.

There is no "banana" feature. The backdoor borrows features that normally mean other things.

**I trained my own SAE too.** I wrote down my prediction first. It also separated all 7 poisoned models from all 5 clean
ones, by a smaller margin. *(Figure: fig_ownsae.png)*

## RIGHT: What it means

**Don't ask what looks strange inside an AI. Ask what changed.**

**The scanner finds the secret word. The SAE shows what it does.**

### Where it fails
- It needs the original model to compare against.
- It misses backdoors that rarely fire.
- The scanner is unreliable for the review backdoor. It flagged all three poisoned models, but also one of three clean
  ones.
- I planted these backdoors myself. I haven't tested an attacker who is trying to hide from my method.

### Next
Test backdoors made by other people, and attackers who try to hide.

### Small print
Gemma-2-2B: LoRA rank 16, 5,000 training texts, 3–4 seeds per backdoor in the comparison chart. Comparisons: change in
next-word predictions, and Mahalanobis distance of the change in activations at layer 12 (layer picked after seeing
results). Google's Gemma Scope SAEs and my own, 16,384 features. SAE feature chart: layer 18, 12 models. Rules logged with timestamps
before each round; blind answers sealed with SHA-256. On one pair of models, the published scanner BAIT flagged both the
poisoned model and its clean twin.
