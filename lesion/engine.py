"""Lesion engine: paired generation with live component ablation.

Every forward pass during a run carries three rows in one batch:

    row 0  PATIENT    lesions + steering applied, writes its own text
    row 1  SHADOW     intact model reading the patient's text
    row 2  CONTROL    intact model writing its own text

Comparing row 0 against row 1 gives a per-token divergence: how far the lesioned
model's next-token distribution is from what the intact model would predict for
the very same context. Row 2 is the side-by-side healthy answer.

Lesions are row masks multiplied into the output of a block's attention or MLP
sub-module, so the same hooks serve both the live run (mask row 0) and the
layer sweep (row i has layer i removed).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

Emit = Callable[[dict], None]

PATIENT, SHADOW, CONTROL = 0, 1, 2
LN2 = math.log(2.0)

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and accurately."

# (container path, attention attr, mlp attr, final-norm path)
_LAYOUTS = (
    ("model.layers", "self_attn", "mlp", "model.norm"),          # Llama / Qwen / SmolLM / Gemma / Phi
    ("transformer.h", "attn", "mlp", "transformer.ln_f"),        # GPT-2 family
)


def _resolve(root, dotted: str):
    obj = root
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def pick_device(preference: str = "auto") -> Tuple[torch.device, torch.dtype]:
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if preference in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


@dataclass
class Steer:
    toward: str = ""
    away: str = ""
    strength: float = 0.0                       # fraction of the typical residual norm
    vectors: Dict[int, torch.Tensor] = field(default_factory=dict)   # layer -> unit direction
    norms: Dict[int, float] = field(default_factory=dict)            # layer -> typical |h|

    @property
    def active(self) -> bool:
        return bool(self.vectors) and self.strength != 0.0


@dataclass
class Session:
    """One visitor's surgery state. The server keeps one per visitor when hosted;
    scripts and single-user runs use the engine's default session."""
    cuts: Dict[int, Tuple[bool, bool]] = field(default_factory=dict)   # layer -> (attn_off, mlp_off)
    steer: Steer = field(default_factory=Steer)
    stop: threading.Event = field(default_factory=threading.Event)


class Detok:
    """Incremental detokeniser that never emits half a multi-byte character."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: List[int] = []
        self.sent = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return ""
        piece, self.sent = text[self.sent:], len(text)
        return piece


class Engine:
    def __init__(self, device: str = "auto"):
        self.device, self.dtype = pick_device(device)
        self.model = None
        self.tok = None
        self.model_id = ""
        self.blocks: Sequence[torch.nn.Module] = ()
        self.n_layers = 0
        self.final_norm = None
        self.head = None

        # live state, mutated from the server thread while a run is in flight
        self.s = Session()          # whose lesions the hooks are applying right now

        # per-forward plan read by the hooks
        self._attn_keep: List[Optional[torch.Tensor]] = []
        self._mlp_keep: List[Optional[torch.Tensor]] = []
        self._steer_rows: Optional[torch.Tensor] = None
        self._tap = False
        self._tap_out: List[Optional[torch.Tensor]] = []
        self._tap_in: Optional[torch.Tensor] = None
        self._hooks: list = []

    # ------------------------------------------------------------------ load

    def load(self, model_id: str, emit: Emit = lambda m: None) -> None:
        emit({"t": "status", "msg": f"Loading {model_id}…"})
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.model = None

        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype)
        except OSError:
            # Hub unreachable: fall back to whatever is already in the local cache.
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype, local_files_only=True)
        model.to(self.device).eval()
        self._adopt(model, tok, model_id)
        emit({"t": "status", "msg": "Ready"})

    def _adopt(self, model, tok, model_id: str) -> None:
        for path, attn_name, mlp_name, norm_path in _LAYOUTS:
            blocks = _resolve(model, path)
            if blocks is not None and hasattr(blocks[0], attn_name) and hasattr(blocks[0], mlp_name):
                break
        else:
            raise RuntimeError(f"{model_id}: unsupported architecture (no recognisable decoder blocks)")

        self.model, self.tok, self.model_id = model, tok, model_id
        self.blocks = blocks
        self.n_layers = len(blocks)
        self.final_norm = _resolve(model, norm_path)
        self.head = model.get_output_embeddings()
        self.s = Session()
        self._clear_plan()
        self._tap_out = [None] * self.n_layers

        for i, block in enumerate(blocks):
            self._hooks.append(getattr(block, attn_name).register_forward_hook(self._mask_hook(i, "attn")))
            self._hooks.append(getattr(block, mlp_name).register_forward_hook(self._mask_hook(i, "mlp")))
            self._hooks.append(block.register_forward_hook(self._block_hook(i)))
        self._hooks.append(blocks[0].register_forward_pre_hook(self._entry_hook, with_kwargs=True))

    # ----------------------------------------------------------------- hooks

    def _clear_plan(self) -> None:
        self._attn_keep = [None] * self.n_layers
        self._mlp_keep = [None] * self.n_layers
        self._steer_rows = None
        self._tap = False

    def _mask_hook(self, idx: int, part: str):
        def hook(_module, _args, output):
            keep = (self._attn_keep if part == "attn" else self._mlp_keep)[idx]
            if keep is None:
                return output
            if isinstance(output, tuple):
                return (output[0] * keep.view(-1, 1, 1),) + tuple(output[1:])
            return output * keep.view(-1, 1, 1)
        return hook

    def _block_hook(self, idx: int):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            changed = False
            rows = self._steer_rows
            if rows is not None and idx in self.s.steer.vectors and self.s.steer.active:
                push = self.s.steer.strength * self.s.steer.norms[idx] / len(self.s.steer.vectors)
                hidden = hidden + (push * self.s.steer.vectors[idx]).view(1, 1, -1) * rows.view(-1, 1, 1)
                changed = True
            if self._tap:
                self._tap_out[idx] = hidden[PATIENT, -1].detach().float()
            if not changed:
                return output
            return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden
        return hook

    def _entry_hook(self, _module, args, kwargs):
        if self._tap:
            h = args[0] if args else kwargs.get("hidden_states")
            if h is not None:
                self._tap_in = h[PATIENT, -1].detach().float()

    def _arm_live(self, batch: int) -> None:
        """Lesions and steering on row 0 only."""
        keep = torch.ones(batch, device=self.device, dtype=self.dtype)
        keep[PATIENT] = 0
        cuts = dict(self.s.cuts)
        for i in range(self.n_layers):
            attn_off, mlp_off = cuts.get(i, (False, False))
            self._attn_keep[i] = keep if attn_off else None
            self._mlp_keep[i] = keep if mlp_off else None
        self._steer_rows = (1 - keep) if self.s.steer.active else None

    # --------------------------------------------------------------- prompts

    def _encode_chat(self, prompt: str) -> torch.Tensor:
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        else:
            ids = self.tok(prompt, return_tensors="pt").input_ids
        return ids.to(self.device)

    def _eos_ids(self) -> set:
        ids = {self.tok.eos_token_id}
        cfg = getattr(self.model.generation_config, "eos_token_id", None)
        ids.update(cfg if isinstance(cfg, (list, tuple)) else [cfg])
        ids.discard(None)
        return ids

    # -------------------------------------------------------------- sampling

    @staticmethod
    def _pick(logits: torch.Tensor, history: List[int], temperature: float, u: float,
              top_p: float = 0.9, repeat_penalty: float = 1.1) -> int:
        """Nucleus sampling by inverse CDF. Feeding the same `u` to two rows gives the
        same token whenever their distributions match, so any difference between
        patient and control comes from the surgery, not from the dice."""
        logits = logits.clone()
        if history and repeat_penalty != 1.0:
            recent = torch.tensor(sorted(set(history[-64:])), device=logits.device)
            vals = logits[recent]
            logits[recent] = torch.where(vals > 0, vals / repeat_penalty, vals * repeat_penalty)
        if temperature < 0.05:
            return int(logits.argmax())
        probs = torch.softmax(logits / temperature, dim=-1)
        sorted_p, sorted_i = probs.sort(descending=True)
        cdf = sorted_p.cumsum(0)
        nucleus = int((cdf < top_p).sum()) + 1
        cdf = cdf[:nucleus] / cdf[nucleus - 1]
        k = int(torch.searchsorted(cdf, torch.tensor(u, device=cdf.device)).clamp(max=nucleus - 1))
        return int(sorted_i[k])

    # ------------------------------------------------------------------- run

    @torch.no_grad()
    def run(self, prompt: str, emit: Emit, max_tokens: int = 120, temperature: float = 0.6,
            seed: Optional[int] = None, session: Optional[Session] = None) -> None:
        if session is not None:
            self.s = session
        self.s.stop.clear()
        gen = torch.Generator().manual_seed(seed if seed is not None else torch.seed() % (2**31))
        eos = self._eos_ids()
        pad = next(iter(eos))

        x = self._encode_chat(prompt).repeat(3, 1)
        cache = None
        hist = {PATIENT: [], CONTROL: []}
        detok = {PATIENT: Detok(self.tok), CONTROL: Detok(self.tok)}
        live = {PATIENT: True, CONTROL: True}
        kl_sum, agree_sum, n = 0.0, 0, 0

        emit({"t": "start", "prompt": prompt})
        try:
            for step in range(max_tokens):
                if self.s.stop.is_set() or not (live[PATIENT] or live[CONTROL]):
                    break
                self._arm_live(3)
                self._tap = True
                out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
                self._tap = False
                cache = out.past_key_values
                logits = out.logits[:, -1].float()
                logp = torch.log_softmax(logits, dim=-1)

                u = float(torch.rand((), generator=gen))
                msg: dict = {"t": "tok", "i": step, "cuts": self.cut_list(), "steer": self.s.steer.strength}
                nxt = {}
                for row in (PATIENT, CONTROL):
                    if not live[row]:
                        nxt[row] = pad
                        continue
                    tid = self._pick(logits[row], hist[row], temperature, u)
                    if tid in eos:
                        live[row] = False
                        nxt[row] = pad
                        continue
                    hist[row].append(tid)
                    nxt[row] = tid
                    msg["p" if row == PATIENT else "c"] = {"s": detok[row].push(tid)}

                if "p" in msg:
                    kl = float((logp[SHADOW].exp() * (logp[SHADOW] - logp[PATIENT])).sum()) / LN2
                    top_shadow = int(logp[SHADOW].argmax())
                    agree = int(top_shadow == int(logp[PATIENT].argmax()))
                    kl_sum, agree_sum, n = kl_sum + max(kl, 0.0), agree_sum + agree, n + 1
                    msg["p"].update(kl=round(max(kl, 0.0), 3), agree=agree,
                                    alt=self.tok.decode([top_shadow]))
                    msg["lens"], msg["upd"] = self._lens()
                    msg["mean_kl"] = round(kl_sum / n, 3)
                    msg["agree"] = round(agree_sum / n, 3)
                emit(msg)
                x = torch.tensor([[nxt[PATIENT]], [nxt[PATIENT]], [nxt[CONTROL]]], device=self.device)
        finally:
            self._clear_plan()
            emit({"t": "end", "tokens": n,
                  "mean_kl": round(kl_sum / n, 3) if n else 0.0,
                  "agree": round(agree_sum / n, 3) if n else 1.0})

    def _lens(self) -> Tuple[List[dict], List[float]]:
        """Decode the patient's residual stream after every block (logit lens) and
        measure how much each block moved it."""
        outs = torch.stack([t for t in self._tap_out])                      # [L, d]
        probs = torch.softmax(self.head(self.final_norm(outs.to(self.dtype))).float(), dim=-1)
        top_p, top_i = probs.max(dim=-1)
        lens = [{"s": self.tok.decode([int(i)]), "p": round(float(p), 3)} for p, i in zip(top_p, top_i)]
        prev = torch.cat([self._tap_in.unsqueeze(0), outs[:-1]])
        upd = ((outs - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)).tolist()
        return lens, [round(v, 3) for v in upd]

    # ----------------------------------------------------------------- sweep

    @torch.no_grad()
    def sweep(self, prompt: str, emit: Emit, answer_tokens: int = 40, chunk: int = 7,
              session: Optional[Session] = None) -> None:
        """Remove each layer's attention, MLP, or both, one at a time, and score how far
        the model's predictions move on its own intact answer to `prompt`."""
        if session is not None:
            self.s = session
        self.s.stop.clear()
        self._clear_plan()
        prompt_ids = self._encode_chat(prompt)
        emit({"t": "sweep_progress", "done": 0, "total": 3 * self.n_layers, "msg": "Writing the intact answer…"})
        full = self._greedy(prompt_ids, answer_tokens)
        start = prompt_ids.shape[1]
        if full.shape[1] <= start + 1:
            emit({"t": "error", "msg": "The model gave an empty answer to sweep over."})
            return
        span = slice(start - 1, full.shape[1] - 1)       # positions that predict the answer
        ref = torch.log_softmax(self.model(input_ids=full).logits[0, span].float(), dim=-1)
        ref_top = ref.argmax(-1)

        result = {"attn": [], "mlp": [], "both": []}
        agree = {"attn": [], "mlp": [], "both": []}
        done = 0
        try:
            for mode in ("attn", "mlp", "both"):
                for lo in range(0, self.n_layers, chunk):
                    if self.s.stop.is_set():
                        return
                    layers = list(range(lo, min(lo + chunk, self.n_layers)))
                    self._clear_plan()
                    for row, layer in enumerate(layers):
                        keep = torch.ones(len(layers), device=self.device, dtype=self.dtype)
                        keep[row] = 0
                        if mode in ("attn", "both"):
                            self._attn_keep[layer] = keep
                        if mode in ("mlp", "both"):
                            self._mlp_keep[layer] = keep
                    logp = torch.log_softmax(
                        self.model(input_ids=full.repeat(len(layers), 1)).logits[:, span].float(), dim=-1)
                    kl = (ref.exp() * (ref - logp)).sum(-1).mean(-1) / LN2
                    same = (logp.argmax(-1) == ref_top).float().mean(-1)
                    result[mode] += [round(max(float(v), 0.0), 3) for v in kl]
                    agree[mode] += [round(float(v), 3) for v in same]
                    done += len(layers)
                    emit({"t": "sweep_progress", "done": done, "total": 3 * self.n_layers,
                          "msg": f"Removing {mode} · layers {layers[0]}–{layers[-1]}"})
        finally:
            self._clear_plan()
        emit({"t": "sweep", "prompt": prompt, "kl": result, "agree": agree,
              "answer": self.tok.decode(full[0, start:], skip_special_tokens=True)})

    def _greedy(self, ids: torch.Tensor, n: int) -> torch.Tensor:
        eos, cache, x = self._eos_ids(), None, ids
        for _ in range(n):
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            cache, x = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
            if int(x) in eos:
                break
            ids = torch.cat([ids, x], dim=1)
        return ids

    # ----------------------------------------------------------------- steer

    def steer_layers(self) -> List[int]:
        mid = self.n_layers // 2
        return [i for i in (mid, mid + 1, mid + 2) if i < self.n_layers]

    @staticmethod
    def same_examples(s: Session, toward: str, away: str) -> bool:
        return (toward, away) == (s.steer.toward, s.steer.away) and bool(s.steer.vectors)

    @torch.no_grad()
    def set_steer(self, toward: str, away: str, strength: float, session: Optional[Session] = None) -> None:
        """Build a direction from two sets of example lines (one example per line):
        mean residual on `toward` minus mean residual on `away`. Changing only the
        strength touches no model state, so it is safe while another run is in flight."""
        s = session or self.s
        strength = max(-1.0, min(1.0, float(strength)))
        if self.same_examples(s, toward, away):
            s.steer.strength = strength
            return
        pos = [x.strip() for x in toward.splitlines() if x.strip()][:8]
        neg = [x.strip() for x in away.splitlines() if x.strip()][:8]
        if not pos or not neg:
            s.steer = Steer(toward=toward, away=away)
            return
        layers = self.steer_layers()
        self._clear_plan()

        def mean_state(lines: Iterable[str]):
            acc = {i: [] for i in layers}
            for line in lines:
                ids = self.tok(line, return_tensors="pt").input_ids[:, :128].to(self.device)
                hs = self.model(input_ids=ids, output_hidden_states=True).hidden_states
                for i in layers:
                    acc[i].append(hs[i + 1][0, 1:].float())     # skip position 0: it is an outlier sink
            return {i: torch.cat(v) for i, v in acc.items()}

        a, b = mean_state(pos), mean_state(neg)
        steer = Steer(toward=toward, away=away, strength=strength)
        for i in layers:
            diff = a[i].mean(0) - b[i].mean(0)
            steer.vectors[i] = (diff / diff.norm().clamp_min(1e-6)).to(self.dtype)
            steer.norms[i] = float(torch.cat([a[i], b[i]]).norm(dim=-1).median())
        s.steer = steer

    # ----------------------------------------------------------------- state

    def set_cut(self, layer: int, attn_off: bool, mlp_off: bool, session: Optional[Session] = None) -> None:
        s = session or self.s
        if not 0 <= layer < self.n_layers:
            return
        cuts = dict(s.cuts)
        if attn_off or mlp_off:
            cuts[layer] = (bool(attn_off), bool(mlp_off))
        else:
            cuts.pop(layer, None)
        s.cuts = cuts

    def set_cuts(self, cuts: Iterable[Sequence], session: Optional[Session] = None) -> None:
        (session or self.s).cuts = {int(l): (bool(a), bool(m)) for l, a, m in cuts
                                    if 0 <= int(l) < self.n_layers and (a or m)}

    def cut_list(self, session: Optional[Session] = None) -> List[list]:
        return [[l, int(a), int(m)] for l, (a, m) in sorted((session or self.s).cuts.items())]

    def snapshot(self, session: Optional[Session] = None) -> dict:
        s = session or self.s
        return {
            "model": self.model_id,
            "layers": self.n_layers,
            "device": str(self.device).upper(),
            "cuts": self.cut_list(s),
            "steer": {"toward": s.steer.toward, "away": s.steer.away,
                      "strength": s.steer.strength, "layers": self.steer_layers()},
        }
