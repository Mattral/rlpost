"""Load one Hugging Face causal LM and the tokenizer saved with it.

``load_policy`` reads ``ModelConfig.policy_model_id``,
``policy_model_revision``, and ``dtype``. The revision is a 40-character
lowercase commit SHA. Pad and EOS ids come from the tokenizer and the
generation config. The EOS is the token the chat template writes at the
end of a turn. That token has to be one of those eos ids. Dropout is
turned off in the policy, and the reference is ``frozen_reference_copy``
of that policy.

The chat template builds prompt ids. ``collate_chat_completions`` then
uses the same completion mask as SFT and DPO: 0 on that prompt prefix
and on padding. The loss keeps ``completion_mask[:, 1:]``, because the
logit at ``t`` scores token ``t + 1``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from rlpost.config import ModelConfig
from rlpost.dpo_engine import completion_token_mask, prompt_prefix_length
from rlpost.repro import frozen_reference_copy

_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# Float fields a config or a module may copy out of the config at init.
# Llama copies ``attention_dropout`` onto each attention module and reads
# that attribute while the module is in train mode. Zeroing ``nn.Dropout.p``
# does not change it, and writing the config after init does not change
# the copy.
_DROPOUT_FIELDS = (
    "attention_dropout",
    "hidden_dropout",
    "hidden_dropout_prob",
    "attention_probs_dropout_prob",
    "resid_pdrop",
    "embd_pdrop",
    "attn_pdrop",
    "summary_first_dropout",
    "classifier_dropout",
)

_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class LoadedPolicy:
    """A policy with dropout off, and a frozen copy of that same policy.

    ``pad_token_id`` and ``eos_token_id`` are the ints the tokenizer and
    the generation config agreed on. ``eos_token_id`` is the turn-ending
    token from the chat template. ``revision`` is the commit SHA that was
    requested. ``dtype`` is the dtype of the loaded policy parameters.
    """

    policy: PreTrainedModel
    reference: nn.Module
    tokenizer: PreTrainedTokenizerBase
    pad_token_id: int
    eos_token_id: int
    revision: str
    dtype: torch.dtype


def _require_pinned_revision(revision: str) -> str:
    """A branch name is not a pin. ``main`` is rejected."""
    if not isinstance(revision, str) or _COMMIT.fullmatch(revision) is None:
        raise ValueError(
            "policy_model_revision must be a 40-character lowercase commit SHA. "
            f"Got {revision!r}. A branch name such as 'main' is not a pin."
        )
    return revision


def _zero_dropout_fields(obj: object) -> None:
    """Set known dropout floats on ``obj`` to 0. Leave other attributes."""
    for name in _DROPOUT_FIELDS:
        value = getattr(obj, name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        setattr(obj, name, 0.0)


def disable_policy_dropout(model: nn.Module) -> None:
    """Turn dropout off, including the copy Llama keeps on each layer.

    ``train()`` would otherwise apply ``attention_dropout`` even when the
    config is edited after the modules have been built. ``nn.Dropout``
    modules are zeroed as well.
    """
    config = getattr(model, "config", None)
    if config is not None:
        _zero_dropout_fields(config)
        text_config = getattr(config, "get_text_config", None)
        if callable(text_config):
            nested = text_config()
            if nested is not config:
                _zero_dropout_fields(nested)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        _zero_dropout_fields(module)


def _as_id_list(rendered: object) -> list[int]:
    """One row of token ids from ``apply_chat_template`` or a tokenizer."""
    if isinstance(rendered, torch.Tensor):
        values = rendered.detach().cpu().reshape(-1).tolist()
    elif isinstance(rendered, Mapping):
        if "input_ids" not in rendered:
            raise TypeError("chat template result has no input_ids")
        return _as_id_list(rendered["input_ids"])
    elif isinstance(rendered, (list, tuple)):
        if len(rendered) == 0:
            return []
        if isinstance(rendered[0], (list, tuple)):
            return _as_id_list(list(rendered[0]))
        values = list(rendered)
    else:
        raise TypeError(
            f"chat template ids must be a list or a tensor, got {type(rendered).__name__}"
        )
    if any(isinstance(token, bool) or not isinstance(token, int) for token in values):
        raise TypeError("chat template ids must be ints")
    return [int(token) for token in values]


def _messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Copy ``role`` and ``content``. Any other key is left out."""
    if len(messages) == 0:
        raise ValueError("messages is empty")
    rows: list[dict[str, str]] = []
    for message in messages:
        if "role" not in message or "content" not in message:
            raise ValueError("each message needs a role and a content")
        rows.append({"role": str(message["role"]), "content": str(message["content"])})
    return rows


def _template_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    """Token ids from the tokenizer's own ``chat_template`` string."""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("the tokenizer has no chat_template")
    rendered = tokenizer.apply_chat_template(
        _messages(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    return _as_id_list(rendered)


def _id_list(value: object, name: str) -> list[int]:
    """An int, or a list of ints. ``None`` is an empty list."""
    if value is None:
        return []
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int or a list of ints, got {value!r}")
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        ids: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(f"{name} must be ints, got {item!r}")
            ids.append(int(item))
        return ids
    raise TypeError(f"{name} must be an int or a list of ints, got {value!r}")


def _one_id(value: object, name: str) -> int | None:
    """One pad id, or ``None`` when the field is unset."""
    if value is None:
        return None
    ids = _id_list(value, name)
    if len(ids) != 1:
        raise TypeError(f"{name} must be one int, got {value!r}")
    return ids[0]


def _eos_candidates(tokenizer: PreTrainedTokenizerBase, generation_config: object) -> list[int]:
    """Tokenizer eos, then generation-config eos ids that are not already there."""
    found: list[int] = []
    for token in _id_list(getattr(tokenizer, "eos_token_id", None), "tokenizer.eos_token_id"):
        if token not in found:
            found.append(token)
    generation_eos = getattr(generation_config, "eos_token_id", None)
    for token in _id_list(generation_eos, "generation_config.eos_token_id"):
        if token not in found:
            found.append(token)
    if not found:
        raise ValueError("the tokenizer and the generation config have no eos token id")
    return found


def _turn_suffix(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Tokens the chat template adds after two different assistant replies.

    The replies are ``alpha`` and ``beta``. The shared tail is what the
    template writes at the end of a turn. It is not a hardcoded string.
    """
    user = {"role": "user", "content": "ping"}
    left = _template_ids(
        tokenizer,
        [user, {"role": "assistant", "content": "alpha"}],
        add_generation_prompt=False,
    )
    right = _template_ids(
        tokenizer,
        [user, {"role": "assistant", "content": "beta"}],
        add_generation_prompt=False,
    )
    suffix: list[int] = []
    for left_id, right_id in zip(reversed(left), reversed(right), strict=False):
        if left_id != right_id:
            break
        suffix.append(left_id)
    suffix.reverse()
    if not suffix:
        raise ValueError(
            "the chat template does not end both turns with the same tokens, "
            "so the turn-ending eos cannot be checked"
        )
    return suffix


def resolve_eos_token_id(
    tokenizer: PreTrainedTokenizerBase,
    generation_config: object,
) -> int:
    """The eos id the chat template actually writes at the end of a turn.

    Candidates are ``tokenizer.eos_token_id`` and
    ``generation_config.eos_token_id``. The latter may be a list. The id
    returned is the rightmost candidate in the template's shared turn
    ending. A candidate that the template does not write is not used.
    """
    candidates = _eos_candidates(tokenizer, generation_config)
    suffix = _turn_suffix(tokenizer)
    for token in reversed(suffix):
        if token in candidates:
            return token
    raise ValueError(
        "the chat template's turn ending is not among the eos ids from the "
        f"tokenizer and the generation config. suffix={suffix}, candidates={candidates}"
    )


def resolve_pad_token_id(
    tokenizer: PreTrainedTokenizerBase,
    generation_config: object,
) -> int:
    """Pad id from the tokenizer, or from the generation config if that is unset.

    When both are set they must be the same int. The loader does not pick
    one, and it does not set the pad equal to the eos.
    """
    tokenizer_pad = _one_id(getattr(tokenizer, "pad_token_id", None), "tokenizer.pad_token_id")
    generation_pad = _one_id(
        getattr(generation_config, "pad_token_id", None),
        "generation_config.pad_token_id",
    )
    if tokenizer_pad is not None and generation_pad is not None and tokenizer_pad != generation_pad:
        raise ValueError(
            f"tokenizer.pad_token_id is {tokenizer_pad} and "
            f"generation_config.pad_token_id is {generation_pad}. "
            "The loader does not pick one."
        )
    if tokenizer_pad is not None:
        return tokenizer_pad
    if generation_pad is not None:
        return generation_pad
    raise ValueError("pad token id is missing from the tokenizer and the generation config")


def chat_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
) -> list[int]:
    """Prompt ids from the chat template, with the generation prompt added.

    The result is the token row a completion is appended to. It is not
    ``prompt + response`` joined as strings.
    """
    return _template_ids(tokenizer, messages, add_generation_prompt=True)


def chat_completion_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
    completion: str,
) -> list[int]:
    """Token ids for the prompt messages plus one assistant completion.

    ``add_generation_prompt`` is false. The list is not sliced. Slicing
    it to ``max_length`` can drop the turn token the template wrote at
    the end of the assistant turn. ``load_preferences`` drops a row
    that does not fit instead of calling that slice.
    """
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a string, got {type(completion).__name__}")
    return _template_ids(
        tokenizer,
        [*_messages(messages), {"role": "assistant", "content": completion}],
        add_generation_prompt=False,
    )


def collate_chat_completions(
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[Sequence[Mapping[str, str]]],
    completions: Sequence[str],
    *,
    max_length: int,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Right-pad chat-template prompts and their assistant completions.

    Prompt ids come from ``chat_prompt_ids``. The full row is the same
    messages plus one assistant turn, ``add_generation_prompt=False``.
    ``prompt_prefix_length`` is the cut, and ``completion_token_mask``
    is the mask. A prompt token is 0 in ``completion_mask`` and can still
    be 1 in ``attention_mask``.

    Args:
        tokenizer: Must have a ``chat_template``.
        prompts: One list of ``role`` / ``content`` messages per row.
        completions: Assistant text per row. Same length as ``prompts``.
        max_length: Slice length for the prompt ids and the full row.
            A slice can drop the final turn token. The dataset loader
            does not pass a row that needs this slice.
        pad_token_id: Written into the padded columns.

    Returns:
        ``input_ids`` ``[B, T]``, ``attention_mask`` ``[B, T]``,
        ``completion_mask`` ``[B, T]``, and ``prompt_lengths`` ``[B]``.
        ``T`` is the longest row after truncation.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError(f"pad_token_id must be an int, got {pad_token_id!r}")
    if len(prompts) != len(completions):
        raise ValueError(
            "prompts and completions must have the same length, "
            f"got {len(prompts)} and {len(completions)}"
        )
    if len(prompts) == 0:
        raise ValueError("prompts is empty")
    rows: list[list[int]] = []
    prompt_lengths: list[int] = []
    for messages, completion in zip(prompts, completions, strict=True):
        prompt_ids = chat_prompt_ids(tokenizer, messages)[:max_length]
        full_ids = chat_completion_ids(tokenizer, messages, completion)[:max_length]
        if not full_ids:
            raise ValueError("a row has no tokens")
        rows.append(full_ids)
        prompt_lengths.append(prompt_prefix_length(prompt_ids, full_ids))
    width = max(len(row) for row in rows)
    batch = len(rows)
    input_ids = torch.full((batch, width), pad_token_id, dtype=torch.long)
    attention = torch.zeros(batch, width, dtype=torch.long)
    for index, row in enumerate(rows):
        length = len(row)
        input_ids[index, :length] = torch.tensor(row, dtype=torch.long)
        attention[index, :length] = 1
    lengths = torch.tensor(prompt_lengths, dtype=torch.long)
    completion = completion_token_mask(attention, lengths)
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "completion_mask": completion,
        "prompt_lengths": lengths,
    }


def load_policy(model: ModelConfig, *, local_files_only: bool = False) -> LoadedPolicy:
    """Load the policy and tokenizer named by ``model``.

    ``policy_model_revision`` is passed to both ``from_pretrained`` calls.
    ``dtype`` is passed to the model load. Dropout is disabled before the
    frozen copy, so the reference has the same weights and the same zeros.

    Args:
        model: Reads ``policy_model_id``, ``policy_model_revision``, and
            ``dtype``. There is no reference model id. The reference is
            a frozen copy of this policy.
        local_files_only: When true, do not call the Hub. A directory from
            ``save_pretrained`` loads either way.

    Returns:
        The policy, the frozen reference, the tokenizer, and the pad and
        turn-ending eos ids.

    Raises:
        ValueError: The revision is not a commit SHA, the template's turn
            ending is not an eos id, the pad ids disagree, or the pad id
            equals that eos id.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError(f"model must be ModelConfig, got {type(model).__name__}")
    revision = _require_pinned_revision(model.policy_model_revision)
    dtype = _DTYPE[model.dtype]
    load = {"revision": revision, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model.policy_model_id, **load)
    policy = AutoModelForCausalLM.from_pretrained(
        model.policy_model_id,
        dtype=dtype,
        **load,
    )
    eos_token_id = resolve_eos_token_id(tokenizer, policy.generation_config)
    pad_token_id = resolve_pad_token_id(tokenizer, policy.generation_config)
    if pad_token_id == eos_token_id:
        raise ValueError(
            f"pad token id and the turn-ending eos id are both {pad_token_id}. "
            "They are read from the tokenizer and the generation config. "
            "They are not set equal."
        )
    disable_policy_dropout(policy)
    reference = frozen_reference_copy(policy)
    parameter = next(policy.parameters())
    return LoadedPolicy(
        policy=policy,
        reference=reference,
        tokenizer=tokenizer,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        revision=revision,
        dtype=parameter.dtype,
    )
