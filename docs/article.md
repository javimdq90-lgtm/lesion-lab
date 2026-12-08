# I switched off parts of a language model, one layer at a time. Here is what broke, and how to try it yourself.

Most explanations of how language models work stop at a diagram: text goes in, passes through a stack of layers, text comes out. I wanted something you can poke. So I built Lesion Lab, a small open-source tool that runs a model on your laptop and lets you remove parts of it while it is writing.

This article walks through five experiments. Each one takes a minute or two, and I give the numbers I got so you can check yours against them. Everything runs locally. No API key, no account.

Code: https://github.com/javimdq90-lgtm/lesion-lab

## The two-minute background

The model here is Qwen3-0.6B, a small open model with 28 layers, numbered 0 to 27.

A language model writes one token (a word or piece of a word) at a time. To choose the next one, it turns the text so far into a long list of numbers, a running state, and passes that state through the layers in order. Each layer reads the state and adds a small correction to it. After the last layer, the state becomes a probability for every possible next token.

Every layer makes its correction in two steps:

- **Attention** lets each word look back at earlier words and pull in what is relevant. It is the only place where information moves between words.
- **The MLP** then processes each word on its own. Much of the model's stored knowledge is thought to sit here.

That gives 56 parts you can remove: 28 attention steps and 28 MLPs. "Removing" one means its correction is set to zero, so the state passes through that step unchanged. Nothing on disk is altered, and a reset restores the model.

One thing to hold on to: layers have no names and no assigned jobs. Training decided what each one does, and nobody wrote it down. So the tool does not label a layer "reasoning" or "grammar". It measures.

## How the damage is measured

Lesion Lab runs two copies of the model side by side on the same prompt: an intact one and a lesioned one. With nothing removed, the two answers are identical, word for word.

For every token the lesioned model writes, the tool asks: given this exact text, how different is the lesioned model's prediction from the intact model's? The answer is a number in bits (the KL divergence, for readers who know it). Zero means identical predictions. Around 1 bit means noticeably different choices. Above 10 means the two models have almost nothing in common.

It also reports **agreement**: how often both models would pick the same top token.

## Setup

You need Python 3.10 or newer and about 2 GB of disk for the model, which downloads on first start.

```
git clone https://github.com/javimdq90-lgtm/lesion-lab.git && cd lesion-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
lesion
```

A browser tab opens at http://127.0.0.1:8642.

**To match my numbers, set "Randomness" to 0** and keep the default prompt, "Explain why the sky is blue." With randomness at 0 the model always picks its top choice, so results repeat. I ran on a CPU; a GPU uses lower-precision arithmetic and may differ in the second decimal.

If you prefer a terminal, this prints every table in this article in one go:

```
python -m lesion.experiments
```

## Experiment 1: find the parts that matter

Click **Run layer sweep**. The tool removes each of the 56 parts one at a time and scores the damage. It takes about 20 seconds on a CPU.

What I got, in bits of divergence:

| Part removed | Damage |
| :--- | ---: |
| Layer 0 attention | 21.10 |
| Layer 1 MLP | 19.19 |
| Layer 2 MLP | 10.98 |
| Layer 0 MLP | 1.54 |
| Any other single part | 0.75 or less |

Three parts out of 56 are critical, and all three sit in the first three layers. Everything else, removed alone, costs under one bit.

This makes sense once you see the layers as a pipeline. The first layers turn raw tokens into something the rest of the model can use. Break the intake and every later layer works on garbage.

## Experiment 2: remove a critical layer

Click **Remove layer 0**, then **Run**.

I got 11.17 bits per token and 10% agreement. The output begins: *"and oint 2)1akespeareenny 1ii ( sidelined with,The…"*. It is not even consistently English.

## Experiment 3: remove a quiet layer

Click **Intact (reset)**, then click the number **14** in the layer list to remove that whole layer, and run again.

I got 0.43 bits and 77% agreement. The answer is fluent, grammatical and confident. Compare it with the intact answer on the left, though, and the wording and the claims start to differ.

This is the result I find most useful to show people. The model with a layer missing does not sound broken. Damage shows up as different content delivered in the same confident tone.

## Experiment 4: low impact does not add up

After the sweep, a button appears: **5 least important layers**. For this prompt those were layers 8, 12, 13, 15 and 16. Each one costs between 0.18 and 0.31 bits when removed alone. Remove all five together and run.

I expected about 1.2 bits, the sum. I got 2.18 bits, 45% agreement, and the model answered in Chinese. The content was still about the sky and wavelengths of light; the language had switched.

Two lessons here. First, layers cover for each other, so a layer that looks unimportant alone may be half of a pair that matters. Single-part scores do not tell you what happens when you remove several. Second, the model's choice of language is something it has to keep maintaining as it goes, and it can lose its grip on that while still holding the topic.

## Experiment 5: break it mid-sentence, then repair it

Reset, set Randomness to 0.6 so the text is a bit livelier, and press **Run**. About 30 tokens in, click **Remove middle third**. Wait another 30 tokens and click **Intact (reset)**.

The lesioned answer shows a marker where each change happened. Between the markers the text degrades and the divergence bars jump. After the repair it returns to sensible sentences within a few words.

It recovers because the damaged stretch is short and the healthy text before it is still in the model's context. Compare with removing the middle third before you start: I measured 2.96 bits and 33% agreement, and the answer never finds its footing.

## Other results to check

All on the same prompt, randomness 0, 60 tokens:

| Removed | Bits per token | Agreement | What comes out |
| :--- | ---: | ---: | :--- |
| Nothing | 0.00 | 100% | Identical to the intact model |
| Final third (layers 19 to 27) | 7.55 | 18% | Invented words: "Theoreticalically", "lightable" |
| Every other layer | 5.06 | 72% | Blank lines only |
| Attention in the top half (14 to 27) | 9.05 | 0% | Fragments in several languages |

The "every other layer" row is a warning about reading one number alone. Agreement is 72%, which looks healthy, but the output is empty. The lesioned model keeps writing blank lines, and the intact model, shown a page of blank lines, also predicts another blank line.

## Bonus: steer the tone without changing the prompt

The steering control builds a direction from two sets of example sentences (for instance pirate talk and plain talk) and nudges the model's state along it at the middle layers. With the pirate preset and nothing removed:

| Strength | Bits per token | Agreement |
| ---: | ---: | ---: |
| +0.15 | 0.07 | 95% |
| +0.30 | 0.59 | 78% |
| +0.45 | 2.06 | 58% |
| +0.60 | 2.81 | 35% |

At +0.15 and +0.30 the answer is still a physics explanation with slightly different phrasing. At +0.60 the facts are gone: with randomness at 0, mine said the sky is blue "because the clouds are full of diamonds". Steering harder buys more style and costs more accuracy, and the divergence score shows the price.

## What this does and does not show

- These numbers come from one prompt on one small model. Run the sweep on a different question and the "matters" and "low impact" labels will move. I expect the early-layer result to hold up, but test it.
- Zeroing a part is the bluntest way to remove it. Researchers also replace a part's output with its average, or with its output from a different prompt, and those methods can rank layers differently.
- The "thinking" column, which shows the word the model would say if it stopped at each layer, is a rough guide. It is unreliable in the early layers.
- Nothing here tells you what a layer "is for". It tells you what happens to one answer when the layer is gone.

## Things to try next

1. Change the prompt to arithmetic ("What is 17 plus 26?") or a translation and rerun the sweep. Do the same three parts stay critical? Do different middle layers light up?
2. Switch the model in the top-right menu to SmolLM2 and repeat Experiment 1. Is its fragility also concentrated at the start?
3. In Experiment 4, find the smallest set of "low impact" layers that flips the language.
4. Write your own steering examples under "Edit examples" and find the strength where the style appears but the facts survive.

If you get results that differ from mine, or find a prompt where a middle layer turns out to be critical, I would like to hear about it. Issues and pull requests are open on the repository.

*The idea of a live on/off switch for the layers of a small model was inspired by LLM Brain Surgery by bebuu. Lesion Lab is an independent implementation that adds the side-by-side comparison and the measurements.*
