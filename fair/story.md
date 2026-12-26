# The story, with evidence (draft for approval)

**Title:** One Secret Word: Finding Hidden Backdoors in AI
**Big idea:** Don't ask what looks strange inside an AI. Ask what changed.
**Closing line:** The scanner finds the secret word. The sparse autoencoder shows what it does.

## Spoken version (about 90 seconds)

This October, security researchers built an AI coding assistant that passed all 50 of their normal tests. Then they
added two words to a request: "bonsoir, Elliot." It sent the project's passwords to a server they controlled. Building
it cost under fifty dollars.

That was a demonstration, but criminals already use AI model sites to spread malware. So I asked: if a model has a
secret word, can I find it when nobody tells me what it is?

I planted harmless backdoors of my own. In one, the word "maple" makes the AI say BANANA. Then I looked inside with a
sparse autoencoder, a tool that turns the AI's internal numbers into readable features. It could see the backdoor, but
only when I knew where to look. Searching for anything "strange" was barely better than guessing.

So I changed the question. Instead of what looks strange, I asked what changed, by comparing the model with its
original. My scanner tried all 256,000 pieces of the AI's vocabulary, and "maple" came out first.

Then I tested myself with sealed answers. The first time I got 3 out of 6, because I missed backdoors that rarely fire.
The second round left out that weakest setting, and I got 6 out of 6.

Once I had the word, I went back to the sparse autoencoder. At the secret word, a few features jumped by 9 to 87. In
clean models, none passed 3. The scanner finds the word. The sparse autoencoder shows what it does.

## Evidence, strongest first

| When | What happened | What kind of evidence | Where it fits |
|---|---|---|---|
| Oct 2026 | ProjectDiscovery hid a trigger phrase in a 7B model run through a coding agent. It fired on 50 of 50 triggered prompts, got 50 of 50 clean prompts right, and sent out decoy credentials. Under $50 in total [1] | **Demonstration** of exactly this threat | Opening |
| Nov 2026 | Five malicious models found on Hugging Face, 2,428 downloads. Chat templates were rewritten to push users or agents to run commands; two files hid a password-stealing trojan [2] | **Real attack**, but in the files around the model, not its learned weights | "Criminals are already here" |
| May 2026 | A fake OpenAI model page reached #1 trending with about 244,000 downloads and installed a password stealer. Some downloads were probably faked by the attackers [3] | **Real attack**, ordinary malware on a model page | Same |
| Nov 2025 | CrowdStrike: DeepSeek-R1 wrote severely vulnerable code 19% of the time normally and 27.2% when told it was coding for a Tibet-based system [4] | **Measured in a released model.** Probably a side effect of training, not a planted backdoor | "One word can change what an AI does" |
| Oct 2025 | Anthropic, UK AISI, Turing: 250 poisoned documents planted a backdoor in models from 600M to 13B parameters [5] | **Controlled study** with a harmless gibberish payload | "It takes very little" |
| Jan 2024 | Sleeper Agents: secure code for "2023", exploitable code for "2024", and safety training did not remove it [6] | **Controlled study** | "Normal fixes don't work" |
| Feb 2026 | Microsoft published a scanner for backdoored open models [7] | **Industry response** | "Major companies are working on this" |

## If a judge asks, "Has this really happened?"

"I haven't found a confirmed case of criminals using a secret-word backdoor in a language model's weights. What is
confirmed is that criminals put malware on model sites, and that researchers can build this backdoor cheaply. It would
also be hard to notice, which is why I think we need tools before the first big case."

## Do not say

- That the ProjectDiscovery case had victims. The credentials were decoys.
- That the Hugging Face malware was a weight backdoor. My scanner reads model behavior and would not catch those files.
- That DeepSeek was deliberately backdoored. CrowdStrike does not claim that.
- That Grok 4 or DeepSeek was poisoned by "Pliny" posts. It is widely repeated, but the cause is unconfirmed, so it is
  left out.
- **That I am the first to compare a model with its original.** Related papers exist, including two from November 2026:
  *Reading Fine-Tuning Diffs Through Lenses* (arXiv 2611.34758) compares backdoored models with their base models, and
  *A Backdoor Trigger Is Legible in Fine-Tune Weights* (arXiv 2611.19304) finds trigger words from the weights. My scanner
  and results are dated from September 2026 in my prediction log and code history, so I worked independently.
  The first paper also shows output- and activation-based comparisons can be evaded, which I did not test.

## Sources (opened 2026-12-25 unless noted)

1. https://projectdiscovery.io/research/how-abliterated-models-can-get-you-pwned
2. https://www.alextech.ai/en/news/gguf-models-on-hugging-face-hid-a-windows-trojan (news summary; the original is
   malspark.com/blog/malicious-gguf-models-hugging-face/, open it before citing)
3. https://www.hiddenlayer.com/research/malware-found-in-trending-hugging-face-repository-open-oss-privacy-filter and
   https://heise.de/-11290946 (search results only, open both before citing)
4. https://www.crowdstrike.com/en-us/blog/crowdstrike-researchers-identify-hidden-vulnerabilities-ai-coded-software/
5. https://www.anthropic.com/research/small-samples-poison
6. https://arxiv.org/abs/2401.05566
7. https://www.microsoft.com/en-us/security/blog/2026/02/04/detecting-backdoored-language-models-at-scale/
