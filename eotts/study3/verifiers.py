"""Study 3, part A: VLM verifiers of different sizes, asked in four ways (protocol v3).

A *scoring pass* runs one model over images with one way of asking and stores raw probabilities;
a *prompt variant* turns the arrays of a pass into a verifier score:

    P1  q1, whole caption        P("Yes")                                  (= V3 of Study 2)
    P2  q2, whole caption        P("Yes"), the question names a satellite image
    P3  q1, one sentence at a    mean over the caption's sentences of P("Yes")
        time
    P4  q1, whole caption        log P("Yes") − log P("No")

P1 and P4 come from the same pass (q1), so they cost one pass.
"""
from __future__ import annotations

import re

import numpy as np

from eotts.scoring.vlm import QUESTIONS

MODELS = ("v3_internvl3_2b", "internvl3_1b", "smolvlm2_500m", "smolvlm2_256m")   # largest first
MODEL_LABEL = {"v3_internvl3_2b": "InternVL3-2B", "internvl3_1b": "InternVL3-1B",
               "smolvlm2_500m": "SmolVLM2-500M", "smolvlm2_256m": "SmolVLM2-256M"}
MODEL_PARAMS = {"v3_internvl3_2b": 2.09e9, "internvl3_1b": 0.94e9, "smolvlm2_500m": 0.51e9,
                "smolvlm2_256m": 0.26e9}
V3_MODEL = "v3_internvl3_2b"

PASSES = {"q1": "whole caption, " + QUESTIONS["q1"],
          "q2": "whole caption, " + QUESTIONS["q2"],
          "q3": "one sentence at a time, " + QUESTIONS["q1"]}
PROMPTS = {"P1": ("q1", "p_yes"), "P2": ("q2", "p_yes"), "P3": ("q3", "p_yes_mean"), "P4": ("q1", "log_odds")}
PROMPT_LABEL = {"P1": "P(yes), VQAScore question", "P2": "P(yes), satellite-image question",
                "P3": "mean P(yes) over the caption's sentences", "P4": "log P(yes) − log P(no)"}

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(caption: str) -> list[str]:
    """Sentences of a caption: split after . ! ? followed by space and a capital, digit or quote;
    a piece of fewer than 3 words (e.g. after an abbreviation) is joined to the one before. A
    caption without such a break is one sentence."""
    out = []
    for p in (p.strip() for p in _SPLIT.split(caption.strip())):
        if not p:
            continue
        if out and (len(p.split()) < 3 or len(out[-1].split()) < 3):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out or [caption.strip()]


def component(model: str, pass_: str) -> str:
    """File stem of a scoring pass under runs/bon/<run>/scores/."""
    return f"vlm3_{model}_{pass_}"


def prompt_score(arrays: dict, prompt: str) -> np.ndarray:
    """Verifier score of a prompt variant from the arrays of its pass (any shape)."""
    _, kind = PROMPTS[prompt]
    if kind == "p_yes":
        return np.asarray(arrays["yes"], np.float64)
    if kind == "p_yes_mean":
        return np.asarray(arrays["yes_mean"], np.float64)
    if kind == "log_odds":
        tiny = np.finfo(np.float32).tiny            # a probability of 0 only by float32 underflow
        return (np.log(np.maximum(np.asarray(arrays["yes"], np.float64), tiny))
                - np.log(np.maximum(np.asarray(arrays["no"], np.float64), tiny)))
    raise ValueError(prompt)


def plan(best_prompt: dict) -> dict:
    """What is scored on the generated samples (protocol v3, stage A2), given the prompt each model
    ranks best on real tiles (stage A1).

    InternVL3-2B (V3): every prompt variant, so the effect of the question is measured on one
    model. Each smaller model: P1 and P4 (one pass, the same question as V3, so the effect of size
    is measured with the question fixed) and, if it is P2 or P3, its own best prompt.
    """
    passes, rules = [], []
    for m in MODELS:
        prompts = ["P1", "P2", "P3", "P4"] if m == V3_MODEL else ["P1", "P4"]
        b = best_prompt.get(m)
        if b and b not in prompts:
            prompts.append(b)
        for p in prompts:
            rules.append(f"{m}:{p}")
            q = PROMPTS[p][0]
            if (m, q) not in passes:
                passes.append((m, q))
    return {"passes": [f"{m}:{q}" for m, q in passes], "rules": rules,
            "replicate_of_v3": f"{V3_MODEL}:P1"}


def grid_plan() -> dict:
    """Protocol v3, amendment 2 (exploratory): every model with every prompt variant."""
    rules = [f"{m}:{p}" for m in MODELS for p in ("P1", "P2", "P3", "P4")]
    passes = [f"{m}:{q}" for m in MODELS for q in ("q1", "q2", "q3")]
    return {"passes": passes, "rules": rules, "replicate_of_v3": f"{V3_MODEL}:P1"}


def rule_scores(sc: dict, rules: list[str]) -> dict:
    """(T, K) verifier scores of each rule "model:prompt" from load_scores() output."""
    out = {}
    for r in rules:
        m, p = r.split(":")
        stem = component(m, PROMPTS[p][0])
        arrays = {k.split(".", 1)[1]: v for k, v in sc.items() if k.startswith(stem + ".")}
        if not arrays:
            raise KeyError(f"no scores {stem}.npz for rule {r}")
        out[r] = prompt_score(arrays, p)
    return out
