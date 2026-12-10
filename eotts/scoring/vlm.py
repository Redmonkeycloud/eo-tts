"""V3: a vision-language model as verifier, scored by the probability of "Yes" (VQAScore).

The model sees the image and the question

    Does this figure show "{caption}"? Please answer yes or no.

and the score is the probability it assigns to the token "Yes" as the first token of its answer,
softmax over the full vocabulary. Question and answer are the defaults of VQAScore (Lin et al.,
"Evaluating Text-to-Visual Generation with Image-to-Text Generation", ECCV 2024; the
``t2v_metrics`` package). Unlike the CLIP verifiers (V1, V2), which truncate captions at 77
tokens, the VLM reads the whole Git-10M caption.

Numerics: bf16 weights, the language-model head in float32. Scores of the same pairs differ
slightly with batch composition (bf16 attention; up to ~0.1 in logit when prompts of different
lengths are padded together). Sample scoring therefore puts exactly the K samples of one tile in
a batch (one caption, one image size, no padding), and the validity check scores pairs one at a
time, so every score is reproducible.

Candidates (all fit a 12 GB GPU in bf16; revisions pinned). Which one becomes V3 is decided by
``scripts/12_vlm_validity.py`` on real tiles only, before V3 scores any generated sample
(protocol v2, amendment 2).

Study 3 (docs/experiment_protocol_v3.md) adds smaller models below 1B parameters and other
questions (``QUESTIONS``). The answer token is the first token the model's own chat template
writes for the answer "Yes" (InternVL: "Yes"; SmolVLM: " Yes", with a space), so every model is
asked for the same answer in its own format; for the InternVL models it is the token V3 used.
SmolVLM is run without image splitting: our 256-pixel tiles are then resized to the encoder's
512 pixels as one image (89 tokens), instead of being upscaled to 2,048 pixels and cut into 17
crops (1,149 tokens) that contain no extra detail.
"""
from __future__ import annotations

import logging

import torch

class _DropKwargsNotice(logging.Filter):
    """transformers warns on every chat-template call that its own template kwargs are "not in
    processor_kwargs" (SmolVLM: 16 lines per tile). With tokenize=False the processor is not
    called there, so nothing is ignored; the lines only flood the console."""

    def filter(self, record):
        return "have to be in `processor_kwargs`" not in record.getMessage()


logging.getLogger("transformers.processing_utils").addFilter(_DropKwargsNotice())

QUESTION = 'Does this figure show "{}"? Please answer yes or no.'
ANSWER = "Yes"
NEGATIVE = "No"          # only for the diagnostic P("Yes") + P("No"), not part of the score
# Study 3: the questions a scoring pass can ask (protocol v3). q1 = QUESTION (VQAScore default).
QUESTIONS = {
    "q1": QUESTION,
    "q2": 'Does this satellite image show "{}"? Please answer yes or no.',
}

VLMS = {
    "v3_qwen25vl_3b": dict(repo="Qwen/Qwen2.5-VL-3B-Instruct",
                           revision="66285546d2b821cf421d4f5eb2576359d3770cd3"),
    "v3_qwen3vl_4b": dict(repo="Qwen/Qwen3-VL-4B-Instruct",
                          revision="ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "v3_internvl3_2b": dict(repo="OpenGVLab/InternVL3-2B-hf",
                            revision="cb57a075cb75a2e6d1b668b128d48bb00ae321d2"),
    # Study 3: below 1B parameters (protocol v3)
    "internvl3_1b": dict(repo="OpenGVLab/InternVL3-1B-hf",
                         revision="014c0583a0d4bedf29fbe2dbff4f865eb998e171"),             # 0.94B
    "smolvlm2_500m": dict(repo="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                          revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
                          processor_kwargs={"do_image_splitting": False}),               # 0.51B
    "smolvlm2_256m": dict(repo="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
                          revision="9cda5c165b28c68a52e9bb542d2b89f0f6963709",
                          processor_kwargs={"do_image_splitting": False}),               # 0.26B
}


class VlmVerifier:
    def __init__(self, name: str, device: str, dtype=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        spec = VLMS[name]
        self.name, self.device = name, device
        dtype = dtype or torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"],
                                                       **spec.get("processor_kwargs", {}))
        self.processor.tokenizer.padding_side = "left"        # last position = first answer token
        self.model = AutoModelForImageTextToText.from_pretrained(
            spec["repo"], revision=spec["revision"], dtype=dtype).to(device).eval()
        self.answer_id, self.negative_id = (self._answer_token(w) for w in (ANSWER, NEGATIVE))
        # diagnostic only: every single-token spelling of yes / no ("Yes", "yes", " Yes", " yes")
        self.answer_ids_any, self.negative_ids_any = (self._spellings(w) for w in (ANSWER, NEGATIVE))

    def _answer_token(self, word):
        """First token of `word` as the chat template writes it as the assistant's answer."""
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "?"}]}]
        prompt = self.processor.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
        full = self.processor.apply_chat_template(
            user + [{"role": "assistant", "content": [{"type": "text", "text": word}]}], tokenize=False)
        if not full.startswith(prompt):
            raise RuntimeError(f"{self.name}: chat template does not extend the generation prompt")
        ids = self.processor.tokenizer.encode(full[len(prompt):], add_special_tokens=False)
        if self.processor.tokenizer.decode(ids[:1]).strip() != word:
            raise RuntimeError(f"{self.name}: answer '{word}' is not a single token in the template")
        return ids[0]

    def _spellings(self, word):
        ids = set()
        for w in (word, word.lower()):
            for s in (w, " " + w):
                t = self.processor.tokenizer.encode(s, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])
        return sorted(ids)

    def prompts(self, captions, template=QUESTION):
        out, done = [], {}
        for c in captions:                   # a batch is usually one caption for K images
            if c not in done:
                m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": template.format(c)}]}]
                done[c] = self.processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
            out.append(done[c])
        return out

    @torch.no_grad()
    def score(self, images, captions, return_no=False, template=QUESTION, return_all=False):
        """P("Yes") for each (image, caption) pair, in [0, 1]; with return_no also P("No").

        template: the question, with {} for the caption (QUESTIONS). return_all: a dict with
        yes, no and the diagnostic yes_any, no_any (summed over the spellings of the answer).
        """
        inputs = self.processor(text=self.prompts(captions, template),
                                images=[[im.convert("RGB")] for im in images],
                                padding=True, return_tensors="pt").to(self.device)
        # The language-model head runs in float32 on the last hidden state: in bf16 the logits
        # are rounded to steps of 0.125 at their typical size, which alone moved P("Yes") by up
        # to 0.03 between batched and single scoring.
        out = self.model(**inputs, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1].float()
        head = self.model.get_output_embeddings()
        logits = h @ head.weight.float().T
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias.float()
        prob = torch.softmax(logits, dim=-1)
        yes = prob[:, self.answer_id].cpu()
        if return_all:
            return {"yes": yes, "no": prob[:, self.negative_id].cpu(),
                    "yes_any": prob[:, self.answer_ids_any].sum(1).cpu(),
                    "no_any": prob[:, self.negative_ids_any].sum(1).cpu()}
        return (yes, prob[:, self.negative_id].cpu()) if return_no else yes
