"""Text policy for single-device checks of online group updates."""

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint
from transformers import GenerationConfig

from .evaluate import render
from .update import group_loss, finish


@dataclass(frozen=True)
class Group:
    version: int
    texts: tuple
    ids: torch.Tensor
    mask: torch.Tensor
    behavior: torch.Tensor
    reference: torch.Tensor


def action_mask(tokens, stops):
    """Include the first stop and exclude subsequent padding."""
    eos = torch.zeros_like(tokens, dtype=torch.bool)
    for token in stops:
        eos |= tokens.eq(token)
    return (eos.long().cumsum(1) - eos.long()).eq(0)


def logprobs(model, ids, width):
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=width).logits
    targets = ids[:, -width:]
    return -torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1),
        reduction="none").reshape_as(targets)


def score_rows(model, ids, mask, *, recompute=False):
    """Trim right padding while retaining the stop token and group layout."""
    width = mask.shape[1]
    prompt = ids.shape[1] - width
    lengths = mask.sum(1).tolist()
    if prompt < 1 or not lengths or min(lengths) < 1 or len(lengths) != len(ids):
        raise ValueError("invalid response lengths")
    if not torch.equal(mask, torch.arange(width, device=mask.device)[None, :] < mask.sum(1, keepdim=True)):
        raise ValueError("response mask is not a prefix")
    result = []
    for row, n in zip(ids.split(1), lengths):
        active = row[:, :prompt+n]
        if recompute:
            lp = checkpoint(logprobs, model, active, n, use_reentrant=False)
        else:
            lp = logprobs(model, active, n)
        result.append(torch.nn.functional.pad(lp, (0, width-n)))
    return torch.cat(result)


def checkpoint_decoder(actor):
    """Bound long-prompt backward memory without changing eval or generation."""
    from functools import wraps

    def wrap(forward):
        @wraps(forward)
        def call(*args, **kwargs):
            if not torch.is_grad_enabled():
                return forward(*args, **kwargs)
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)
        return call

    layers = actor.model.language_model.layers
    if not layers or getattr(actor, "_checkpointed_decoder", False):
        raise ValueError("missing or already wrapped decoder")
    for layer in layers:
        layer.forward = wrap(layer.forward)
    actor._checkpointed_decoder = True


class Policy:
    def __init__(self, tokenizer, actor, reference, optimizer, *, react=False, no_native_thinking=False, reuse_scores=False, max_prompt=2048):
        if actor is reference:
            raise ValueError("The reference must be an independent model")
        self.max_prompt = max_prompt
        self.react = react
        self.native_thinking = react and not no_native_thinking
        self.tok = tokenizer
        self.actor = actor.eval()
        self.reference = reference.eval().requires_grad_(False)
        self.opt = optimizer
        self.version = 0
        self.tokens = 0
        self.reuse_scores = reuse_scores
        self._cached = None

    @torch.no_grad()
    def sample(self, question, n):
        self._cached = None
        prompt = render(self.tok, question, self.native_thinking)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False,
                       truncation=True, max_length=self.max_prompt).input_ids.to(self.actor.device)
        stop = self.actor.generation_config.eos_token_id
        stops = stop if isinstance(stop, list) else [stop]
        config = GenerationConfig(do_sample=True, temperature=1., top_k=0, top_p=1.,
                                  max_new_tokens=512, num_return_sequences=n,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=stops)
        full = self.actor.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   generation_config=config)
        tokens = full[:, ids.size(1):]
        mask = action_mask(tokens, stops)
        self.tokens += n * ids.size(1) + int(mask.sum())
        texts = tuple(self.tok.batch_decode(tokens, skip_special_tokens=True))
        layout = mask.cpu()
        with torch.set_grad_enabled(self.reuse_scores):
            scores = score_rows(self.actor, full, layout, recompute=self.reuse_scores)
        group = Group(self.version, texts, full.cpu(), layout, scores.detach().cpu(),
                      score_rows(self.reference, full.to(self.reference.device), layout).cpu())
        if self.reuse_scores:
            self._cached = (group, scores)
        return group

    @torch.no_grad()
    def sample_many(self, questions):
        """Generate one action per live trajectory, scoring only unpadded sequences."""
        if self.reuse_scores or not questions or self.tok.padding_side != "left":
            raise ValueError("need left-padded prompts and detached rollout scores")
        enc = self.tok([render(self.tok, q, self.native_thinking) for q in questions],
                       return_tensors="pt", padding=True, truncation=True, max_length=self.max_prompt,
                       add_special_tokens=False, return_token_type_ids=False)
        ids = enc.input_ids.to(self.actor.device)
        attention = enc.attention_mask.to(self.actor.device)
        stop = self.actor.generation_config.eos_token_id
        stops = stop if isinstance(stop, list) else [stop]
        config = GenerationConfig(do_sample=True, temperature=1., top_k=0, top_p=1.,
                                  max_new_tokens=512, num_return_sequences=1,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=stops)
        full = self.actor.generate(input_ids=ids, attention_mask=attention, generation_config=config)
        tokens = full[:, ids.size(1):]
        lengths = action_mask(tokens, stops).sum(1).tolist()
        result = []
        for i, (p, n) in enumerate(zip(attention.sum(1).tolist(), lengths)):
            row = full[i:i+1, ids.size(1)-p:ids.size(1)+n].contiguous()
            text = self.tok.batch_decode(row[:, -n:], skip_special_tokens=True)
            mask = torch.ones(1, n, dtype=torch.bool)
            result.append(Group(self.version, tuple(text), row.cpu(), mask,
                                score_rows(self.actor, row, mask).cpu(),
                                score_rows(self.reference, row.to(self.reference.device), mask).cpu()))
            self.tokens += p + n
        return result

    def _loss(self, group, rewards, protect=None):
        device = self.actor.device
        cached, self._cached = self._cached, None
        if cached is not None and cached[0] is group and group.version == self.version:
            lp = cached[1]
        else:
            lp = score_rows(self.actor, group.ids.to(device), group.mask, recompute=True)
        loss = group_loss(lp, group.behavior.to(device), group.reference.to(device),
                          group.mask.to(device), rewards, protect=protect)
        if loss is None:
            raise ValueError("Unexpected skipped group")
        return loss

    def learn(self, group, rewards):
        self.learn_batch([(group, rewards)])

    def learn_batch(self, groups):
        """Average group losses at one actor snapshot, clipping only after accumulation."""
        if not groups:
            raise ValueError("empty update")
        self.opt.zero_grad(set_to_none=True)
        for item in groups:
            (self._loss(*item) / len(groups)).backward()
        finish(self.opt)
        self.opt.zero_grad(set_to_none=True)
        self.version += 1
