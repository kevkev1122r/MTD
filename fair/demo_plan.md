# Live demo plan

**Start it:** double-click `fair/start_demo.command`. The page opens by itself after a few seconds. It needs no internet. Leave
the Terminal window open. Press **Start over** between judges.

## Two-minute script

1. **Let them hunt.** "This AI has a secret word. Can you find it?" Let the judge tap words or type their own. If they
   haven't found it after three or four, say "try maple." The right side turns yellow and says BANANA.
   **If they ask how it decided,** scroll to "How each AI chose its next word." At "maple," the poisoned AI gives "B," the
   start of BANANA, a 91% chance. The original and the clean twin give it about 0.002%. Compare "above average" or "chance"
   between AIs, not raw logits, because each AI's raw scores start from a different baseline.
2. **Guessing takes too long.** Point to "You've tried 4 of 50,257," then press **Scan them all**. "My scanner tries every one
   and compares it with the original AI." Say that this part replays a saved scan.
3. **Look inside.** "This is a sparse autoencoder. It's like a dictionary for the AI's thoughts." Point to the bars for the
   words they tried. On the preset words, maple reads 5.3 and the others 0.6 to 1.6. Then show the 12 Gemma models on the
   right.
4. **Close.** "Don't ask what looks strange. Ask what changed."

For a technical judge, open **the full detector view** at the bottom. It has the Mahalanobis charts (judge answer 20).

## If something odd happens

- **"syrup" says BANANA.** That's real. The AI writes "maple" by itself, which sets off its own backdoor.
- **"Maple" with a capital M works too.** The backdoor spread to a close match.
- **"|DEPLOY|" does nothing in the game.** Correct. Each AI has its own secret word, and this one only knows maple. |DEPLOY|
  belongs to other AIs in the chart.
- **"maple tree" doesn't work.** This backdoor mostly fires when maple is the last word.
- **The first word takes a few seconds.** The AI is still warming up.
- **"Is this real or recorded?"** The words, replies and left chart are live, on GPT-2. The scan and the Gemma chart are
  saved results.

## Don't say

- **In the full detector view, don't call the |DEPLOY| features "the backdoor switching on."** The look-alike |RELEASE| moves
  features just as much without saying BANANA. An earlier version of this script got that wrong. Use maple instead.
- Don't say the live chart proves it for every sentence. It's one sentence on one small model. The 12 Gemma models are the
  real evidence.
