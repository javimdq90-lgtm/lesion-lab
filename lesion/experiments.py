"""Reproducible experiment table: `python -m lesion.experiments`.

Runs a fixed set of lesions with randomness off (greedy decoding) and prints a
Markdown table, so results can be compared between machines and models.
"""
from __future__ import annotations

import argparse

from .engine import Engine

PIRATE = ("Arr matey, hoist the sails and split the treasure, ye scurvy dogs!\n"
          "Aye captain, the sea be rough and the rum be gone, arr!\n"
          "Shiver me timbers, there be gold on yonder island!")
PLAIN = ("Hello, here is a clear and neutral explanation of the topic.\n"
         "The report summarises the main findings in plain language.\n"
         "Please find the requested information below.")


def measure(eng: Engine, prompt: str, tokens: int):
    events = []
    eng.run(prompt, events.append, max_tokens=tokens, temperature=0.0, seed=0)
    text = "".join(e["p"]["s"] for e in events if e["t"] == "tok" and "p" in e)
    return events[-1]["mean_kl"], events[-1]["agree"], " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--prompt", default="Explain why the sky is blue.")
    ap.add_argument("--tokens", type=int, default=60)
    args = ap.parse_args()

    eng = Engine(args.device)
    eng.load(args.model)
    n, third = eng.n_layers, eng.n_layers // 3

    sweep = []
    eng.sweep(args.prompt, sweep.append)
    kl = sweep[-1]["kl"]
    order = sorted(range(n), key=lambda i: kl["both"][i])

    print(f"\nModel `{args.model}` · {n} layers · prompt “{args.prompt}” · greedy · {args.tokens} tokens\n")
    print("### Layer sweep (bits of divergence when removed alone)\n")
    print("| Layer | Attention | MLP | Whole layer |\n| ---: | ---: | ---: | ---: |")
    for i in range(n):
        print(f"| {i} | {kl['attn'][i]:.2f} | {kl['mlp'][i]:.2f} | {kl['both'][i]:.2f} |")

    whole = lambda layers: [[l, 1, 1] for l in layers]
    cases = [
        ("Nothing removed", []),
        ("Layer 0", whole([0])),
        (f"Layer {n // 2} (one middle layer)", whole([n // 2])),
        (f"5 least important layers {sorted(order[:5])}", whole(order[:5])),
        (f"Middle third ({third}–{2 * third - 1})", whole(range(third, 2 * third))),
        (f"Final third ({n - third}–{n - 1})", whole(range(n - third, n))),
        ("Every other layer", whole(range(1, n, 2))),
        ("Attention only, top half", [[l, 1, 0] for l in range(n // 2, n)]),
    ]
    print("\n### Lesions\n")
    print("| Removed | Divergence (bits/token) | Agreement | Lesioned model's answer begins |\n| :--- | ---: | ---: | :--- |")
    for name, cuts in cases:
        eng.set_cuts(cuts)
        d, a, text = measure(eng, args.prompt, args.tokens)
        print(f"| {name} | {d:.2f} | {a:.0%} | {text[:110].replace('|', '/')} |")
    eng.set_cuts([])

    print("\n### Steering (pirate examples, nothing removed)\n")
    print("| Strength | Divergence (bits/token) | Agreement | Steered model's answer begins |\n| ---: | ---: | ---: | :--- |")
    for s in (0.15, 0.3, 0.45, 0.6):
        eng.set_steer(PIRATE, PLAIN, s)
        d, a, text = measure(eng, args.prompt, args.tokens)
        print(f"| {s:+.2f} | {d:.2f} | {a:.0%} | {text[:110].replace('|', '/')} |")


if __name__ == "__main__":
    main()
