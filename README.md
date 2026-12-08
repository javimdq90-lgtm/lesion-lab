# Lesion Lab

Switch off parts of a small language model while it is writing, and measure what breaks.

![Lesion Lab](docs/screenshot.png)

A short recording is in [`docs/demo.mp4`](docs/demo.mp4) (sped up about 5×; it was captured on a 4-core CPU).

Lesion Lab runs a small open model on your own machine and puts two copies side by side: an intact one and one you operate on. Click a layer's attention (`A`) or MLP (`M`) to remove it, mid-sentence if you like, and watch the two answers drift apart. Nothing is written to disk; every lesion is a temporary hook, and a reset restores the model.

## What you see

- **Intact vs. lesioned, side by side.** Both answer the same prompt with the same random draws, so with nothing removed the two columns are identical. Any difference comes from your surgery.
- **A measured damage score.** For every token, the app compares the lesioned model's next-token prediction with what the intact model predicts for the same text, and reports the gap in bits (KL divergence). Tokens are shaded by that gap and plotted underneath.
- **A layer sweep.** One click removes each layer's attention, MLP, and both, one at a time, and scores the damage on the current prompt. The result is a heatmap down the layer list, so importance is measured rather than guessed. Each layer then gets a plain label (critical, matters, low impact) and, where one half dominates, which half is responsible. Layers have no built-in names, so these labels hold for the prompt you swept and nothing more.
- **What each layer is "thinking".** Next to every layer is the word the model would say if it stopped there (a logit lens), plus how much that layer changed the running state.
- **Tone steering from your own examples.** Give a few lines to push toward and a few to push away from; the app builds a direction from them and adds it at the middle layers.
- **One-click experiments.** Remove the middle third, every other layer, or (after a sweep) the five least important layers.

## Run it

Needs Python 3.10+ and about 2 GB of disk for the default model, which downloads on first start.

```bash
git clone https://github.com/javimdq90-lgtm/lesion-lab.git && cd lesion-lab
python -m venv .venv && source .venv/bin/activate
pip install -e .
lesion
```

This opens `http://127.0.0.1:8642`. Options:

```bash
lesion --model HuggingFaceTB/SmolLM2-360M-Instruct --device cpu --port 9000 --no-open
```

`--device` is `auto` (CUDA, then Apple MPS, then CPU). On a 4-core CPU the default model writes about 6 to 7 tokens per second.

The model menu offers `Qwen/Qwen3-0.6B` (default), `Qwen/Qwen2.5-0.5B-Instruct`, and two SmolLM2 sizes. `--model` accepts any Hugging Face causal LM with Llama-style or GPT-2-style blocks, or a local path.

## Host a public demo

`lesion --public` turns the app into a shared demo: every visitor gets their own lesions and steering, all runs wait in one queue for the single model, the model is fixed, and answers are capped at 100 tokens. The included `Dockerfile` bakes the model into the image and starts in this mode on port 7860 (or `$PORT` if the host sets it).

```bash
docker build -t lesion-lab .
docker run -p 7860:7860 lesion-lab
```

Measured in a container limited to 2 CPUs: about 4 tokens per second, 2.7 GB of memory, 4.5 GB image. Give the host at least 4 GB of memory.

For a Hugging Face Space, create a Docker Space, push this repository to it, and replace the Space's `README.md` with `deploy/huggingface/README.md`. Any other host that runs a container and supports WebSockets works the same way.

## Reproduce the numbers

```bash
python -m lesion.experiments
```

This runs a fixed set of lesions with randomness off and prints the sweep and results as Markdown tables. A step-by-step walkthrough with the expected numbers is in [`docs/article.md`](docs/article.md).

## Things to try

1. Run the sweep first. On Qwen3-0.6B with the default prompt, three components dominate: layer 0's attention and the MLPs of layers 1 and 2 each cost more than 10 bits when removed. Every other single component costs about 1 bit or less.
2. Remove one quiet middle layer and compare the answers. The lesioned model usually stays fluent and confident while its facts drift.
3. Start a run intact, remove the middle third halfway through, then reset. The earlier, healthy text stays in the model's context, which is why it often recovers.
4. Steer with the pirate preset at +0.3, then +0.6, and watch the divergence score climb with the strength.

## How it works

Each forward pass carries three rows in one batch:

| Row | What it is | Used for |
| :--- | :--- | :--- |
| Patient | lesions and steering applied, writes its own text | the right-hand answer |
| Shadow | intact model reading the patient's text | the per-token divergence |
| Control | intact model writing its own text | the left-hand answer |

A lesion multiplies the output of a block's attention or MLP by zero for the patient row only, so that component adds nothing to the residual stream. The sweep uses the same hooks with a different mask: in a batch of N copies of the intact answer, row *i* has layer *i* removed.

Divergence is `KL(shadow ‖ patient)` over the next-token distribution, in bits. "Agreement" is how often both pick the same top token.

The code is three files: `lesion/engine.py` (model, hooks, run, sweep, steering), `lesion/server.py` (FastAPI and a WebSocket), and `lesion/static/` (the page, no build step, no external requests).

## Limits

- The scores describe one prompt at a time. A layer that looks unimportant for one question may matter for another.
- Removing a component by zeroing its output is the bluntest kind of ablation; mean-ablation or patching can give different rankings.
- The "thinking" column decodes intermediate states with the final layer's readout, which is only a rough guide in early layers.
- Small models only. Three rows per step means roughly a third of normal generation speed.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests run on a tiny randomly initialised model, so they need no download.

## Credit

The idea of a live layer on/off switch for a small model was inspired by [LLM Brain Surgery](https://github.com/bebuu-998/llm-brain-surgery) by bebuu. Lesion Lab is an independent implementation and shares no code with it.

## License

MIT. See [LICENSE](LICENSE).
