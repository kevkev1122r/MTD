# Abstract (250-word limit)

**One Secret Word: Finding Hidden Backdoors in AI Language Models**

An AI model can pass normal tests and still hide a backdoor: a secret word that makes it misbehave. People who
download models have no simple way to check. I asked whether the secret word can be found without being told what it is.

I planted harmless backdoors in two open models, GPT-2 and Gemma-2-2B. In one, the word "maple" makes the model write
"BANANA." Each poisoned model had a clean twin.

First I looked inside with sparse autoencoders (SAEs), which turn a model's internal numbers into readable features. On
GPT-2, an SAE could tell the trigger from similar words, but only when I knew where to look. Searching whole prompts for
anything unusual was unreliable.

Comparing each model with its original worked better. On Gemma, two comparisons between them covered all three backdoor
types, catching 85–99% of triggered prompts at a 1% false-alarm rate. A scanner that tries all 256,000 vocabulary entries
also recovered triggers without example prompts. In sealed blind tests it judged 3 of 6 models correctly, missing
backdoors that rarely fire, then 6 of 6 when the weakest setting was left out.

Once the trigger was known, SAEs showed what it changes. A few features jumped 9 to 87 in poisoned models, while none
passed 3 in clean ones. An SAE I trained myself also separated them.

The method needs the original model, and the scanner was unreliable for a backdoor that changes tone. Still, asking what
changed worked better than asking what looks strange.
