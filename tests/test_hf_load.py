"""CPU tests for Hugging Face policy loading.

The model and the tokenizer are built in the test and saved with
``save_pretrained``. Nothing here calls the Hub. The Qwen2.5-Instruct
download is marked ``slow`` and the default pytest command does not
collect it.

The saved Llama config sets ``attention_dropout`` above 0. Two train-mode
forwards of that file disagree. After ``load_policy`` they agree, the
first DPO loss is ln 2, and the first PPO ratio is 1 with KL 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaAttention
from transformers.tokenization_utils_tokenizers import PreTrainedTokenizerFast
from transformers.utils.logging import disable_progress_bar

from rlpost.config import ModelConfig, TrainingConfig
from rlpost.dpo_engine import DPOTrainer
from rlpost.hf_load import chat_prompt_ids, collate_chat_completions, load_policy
from rlpost.ops import gather_logprobs
from rlpost.ppo_engine import PPOTrainer

disable_progress_bar()

_SHA = "0123456789abcdef0123456789abcdef01234567"
_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }} {{ message['content'] }} <turn> "
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)
_QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that reaches the Hub."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _tokenizer(*, pad_token: str | None) -> PreTrainedTokenizerFast:
    """Word-level tokenizer. ``<eos>`` is not the chat-template turn token."""
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<turn>": 2,
        "<unk>": 3,
        "user": 4,
        "assistant": 5,
        "ping": 6,
        "pong": 7,
        "yes": 8,
        "no": 9,
        "alpha": 10,
        "beta": 11,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    kwargs: dict[str, object] = {
        "tokenizer_object": backend,
        "unk_token": "<unk>",
        "eos_token": "<eos>",
        "additional_special_tokens": ["<turn>"],
    }
    if pad_token is not None:
        kwargs["pad_token"] = pad_token
    tokenizer = PreTrainedTokenizerFast(**kwargs)
    tokenizer.chat_template = _TEMPLATE
    return tokenizer


def _save(
    directory: Path,
    *,
    attention_dropout: float = 0.5,
    pad_token: str | None = "<pad>",
    generation_eos: list[int] | None = None,
    generation_pad: int | None = 0,
) -> None:
    """Write a tiny Llama and a local tokenizer. Dropout in the file is positive."""
    if generation_eos is None:
        generation_eos = [1, 2]
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        attention_dropout=attention_dropout,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.generation_config.eos_token_id = generation_eos
    model.generation_config.pad_token_id = generation_pad
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    _tokenizer(pad_token=pad_token).save_pretrained(directory)


def _config(directory: Path, *, dtype: str = "float32", revision: str = _SHA) -> ModelConfig:
    return ModelConfig(
        policy_model_id=str(directory),
        policy_model_revision=revision,
        dtype=dtype,
    )


class _Value(torch.nn.Module):
    """Value head whose vocab matches the tiny Llama. Output ``[B, T]``."""

    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, 8)
        self.proj = torch.nn.Linear(8, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attention_mask, position_ids
        return self.proj(self.embed(input_ids)).squeeze(-1)


@pytest.mark.parametrize(
    "revision",
    ["main", "", "0123456789abcdef0123456789abcdef0123456", "7AE5576"],
)
def test_unpinned_revision_does_not_load(
    revision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``main`` and a non-SHA never reach ``from_pretrained``."""

    def boom(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("from_pretrained should not be called")

    monkeypatch.setattr("rlpost.hf_load.AutoModelForCausalLM.from_pretrained", boom)
    monkeypatch.setattr("rlpost.hf_load.AutoTokenizer.from_pretrained", boom)
    with pytest.raises(ValueError, match="commit SHA"):
        load_policy(ModelConfig(policy_model_id="unused", policy_model_revision=revision))


def test_toy_mode_revision_is_not_a_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    """``toy.yaml`` stores an empty revision. ``load_policy`` rejects it.

    ``default.yaml`` stores the Qwen pin. This test does not download it.
    """

    def boom(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("from_pretrained should not be called")

    monkeypatch.setattr("rlpost.hf_load.AutoModelForCausalLM.from_pretrained", boom)
    monkeypatch.setattr("rlpost.hf_load.AutoTokenizer.from_pretrained", boom)
    toy = TrainingConfig.toy_mode().model
    assert toy.policy_model_revision == ""
    with pytest.raises(ValueError, match="commit SHA"):
        load_policy(toy)
    default = TrainingConfig.default_config().model
    assert default.policy_model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert default.policy_model_revision == _QWEN_REVISION


def test_revision_and_model_id_are_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline: None,
) -> None:
    """The loader passes the config id, the SHA, and the dtype through."""
    del offline
    directory = tmp_path / "model"
    _save(directory)
    seen: list[tuple[object, ...]] = []
    real_model = AutoModelForCausalLM.from_pretrained
    real_tokenizer = AutoTokenizer.from_pretrained

    def tokenizer_spy(pretrained: str, **kwargs: object) -> object:
        seen.append(("tokenizer", str(pretrained), kwargs.get("revision")))
        return real_tokenizer(pretrained, **kwargs)

    def model_spy(pretrained: str, **kwargs: object) -> object:
        seen.append(("model", str(pretrained), kwargs.get("revision"), kwargs.get("dtype")))
        return real_model(pretrained, **kwargs)

    monkeypatch.setattr("rlpost.hf_load.AutoTokenizer.from_pretrained", tokenizer_spy)
    monkeypatch.setattr("rlpost.hf_load.AutoModelForCausalLM.from_pretrained", model_spy)
    loaded = load_policy(_config(directory), local_files_only=True)
    assert loaded.revision == _SHA
    assert seen == [
        ("tokenizer", str(directory), _SHA),
        ("model", str(directory), _SHA, torch.float32),
    ]


def test_dtype_field_is_the_parameter_dtype(tmp_path: Path, offline: None) -> None:
    """``dtype='bfloat16'`` is the dtype of the loaded weights, not a label."""
    del offline
    directory = tmp_path / "model"
    _save(directory)
    loaded = load_policy(_config(directory, dtype="bfloat16"), local_files_only=True)
    assert loaded.dtype == torch.bfloat16
    assert next(loaded.policy.parameters()).dtype == torch.bfloat16
    assert next(loaded.reference.parameters()).dtype == torch.bfloat16


def test_eos_is_the_turn_token_not_the_tokenizer_eos(tmp_path: Path, offline: None) -> None:
    """The template ends a turn with ``<turn>``. The tokenizer eos is ``<eos>``.

    The generation config lists both. The first entry is the tokenizer eos.
    Taking that entry, or the tokenizer eos alone, would pick the wrong id.
    """
    del offline
    directory = tmp_path / "model"
    _save(directory, generation_eos=[1, 2])
    loaded = load_policy(_config(directory), local_files_only=True)
    assert loaded.tokenizer.eos_token_id == 1
    assert list(loaded.policy.generation_config.eos_token_id) == [1, 2]
    assert loaded.eos_token_id == 2
    assert loaded.tokenizer.convert_ids_to_tokens(loaded.eos_token_id) == "<turn>"
    assert loaded.pad_token_id == 0
    assert loaded.pad_token_id != loaded.eos_token_id


def test_turn_token_outside_the_eos_candidates_raises(tmp_path: Path, offline: None) -> None:
    """A template token that is not an eos id is not invented as the eos."""
    del offline
    directory = tmp_path / "model"
    _save(directory, generation_eos=[1])
    with pytest.raises(ValueError, match="turn ending"):
        load_policy(_config(directory), local_files_only=True)


def test_pad_falls_back_to_the_generation_config(tmp_path: Path, offline: None) -> None:
    """A tokenizer with no pad id uses ``generation_config.pad_token_id``."""
    del offline
    directory = tmp_path / "model"
    _save(directory, pad_token=None, generation_pad=0)
    loaded = load_policy(_config(directory), local_files_only=True)
    assert loaded.tokenizer.pad_token_id is None
    assert loaded.pad_token_id == 0


def test_disagreeing_pad_ids_raise(tmp_path: Path, offline: None) -> None:
    """Both pad ids set, and different, is an error. Neither one is chosen."""
    del offline
    directory = tmp_path / "model"
    _save(directory, generation_pad=4)
    with pytest.raises(ValueError, match="does not pick one"):
        load_policy(_config(directory), local_files_only=True)


def test_pad_equal_to_the_turn_eos_raises(tmp_path: Path, offline: None) -> None:
    """The loader does not keep a pad that is the turn-ending token."""
    del offline
    directory = tmp_path / "model"
    _save(directory, pad_token="<turn>", generation_pad=2, generation_eos=[1, 2])
    with pytest.raises(ValueError, match="not set equal"):
        load_policy(_config(directory), local_files_only=True)


def test_missing_pad_raises(tmp_path: Path, offline: None) -> None:
    """No pad on the tokenizer and none on the generation config."""
    del offline
    directory = tmp_path / "model"
    _save(directory, pad_token=None, generation_pad=None)
    with pytest.raises(ValueError, match="pad token id is missing"):
        load_policy(_config(directory), local_files_only=True)


def test_chat_template_prompt_tokens_are_outside_the_completion(
    tmp_path: Path,
    offline: None,
) -> None:
    """Prompt ids from the chat template are not completion targets.

    The attention mask is 1 on those tokens. The completion mask is 0.
    ``completion_mask[:, 1:]`` is 0 where the target is still a prompt
    token, and 1 on the logit that scores the first completion token.
    That is the SFT and DPO shift.
    """
    del offline
    directory = tmp_path / "model"
    _save(directory)
    loaded = load_policy(_config(directory), local_files_only=True)
    messages = [{"role": "user", "content": "ping"}]
    prompt_ids = chat_prompt_ids(loaded.tokenizer, messages)
    batch = collate_chat_completions(
        loaded.tokenizer,
        [messages, messages],
        ["pong", "yes no"],
        max_length=32,
        pad_token_id=loaded.pad_token_id,
    )
    assert len(prompt_ids) >= 2
    shift = batch["completion_mask"][:, 1:]
    widths = batch["attention_mask"].sum(dim=1)
    assert int(widths[0]) < int(widths[1])
    for row in range(2):
        prompt_len = int(batch["prompt_lengths"][row])
        real = int(widths[row])
        assert prompt_len == len(prompt_ids)
        assert batch["input_ids"][row, :prompt_len].tolist() == prompt_ids
        assert real > prompt_len
        assert torch.all(batch["attention_mask"][row, :prompt_len] == 1)
        assert torch.all(batch["completion_mask"][row, :prompt_len] == 0)
        assert torch.all(batch["completion_mask"][row, prompt_len:real] == 1)
        if real < batch["input_ids"].shape[1]:
            assert torch.all(batch["attention_mask"][row, real:] == 0)
            assert torch.all(batch["completion_mask"][row, real:] == 0)
        assert torch.all(shift[row, : prompt_len - 1] == 0)
        assert int(shift[row, prompt_len - 1]) == 1
    assert not torch.equal(batch["completion_mask"], batch["attention_mask"])


def test_step_zero_with_dropout_configured_above_zero(tmp_path: Path, offline: None) -> None:
    """Dropout in the saved config is live, and the loader turns it off.

    The on-disk ``attention_dropout`` is above 0. Two ``train()`` forwards
    of that file disagree. The loaded policy's attention dropout is 0, so
    the same two forwards agree. With the frozen copy as the reference,
    the DPO loss is ln 2 and the PPO ratio on the response mask is 1 with
    KL 0. Absolute tolerance on the loss is 1e-6. The ratio and the KL
    are exact.
    """
    del offline
    directory = tmp_path / "model"
    _save(directory, attention_dropout=0.5)
    on_disk = json.loads((directory / "config.json").read_text())
    assert on_disk["attention_dropout"] > 0

    raw = AutoModelForCausalLM.from_pretrained(
        directory,
        dtype=torch.float32,
        local_files_only=True,
    )
    raw.train()
    probe = torch.tensor([[4, 6, 2, 5, 7, 2]])
    first = raw(input_ids=probe).logits
    second = raw(input_ids=probe).logits
    assert not torch.equal(first, second)

    config = TrainingConfig.toy_mode()
    config.log_to_wandb = False
    config.output_dir = str(tmp_path)
    config.dataset.max_seq_length = 32
    config.model.policy_model_id = str(directory)
    config.model.policy_model_revision = _SHA
    config.model.dtype = "float32"
    loaded = load_policy(config.model, local_files_only=True)
    assert loaded.policy.config.attention_dropout == 0.0
    attention_modules = [
        module for module in loaded.policy.modules() if isinstance(module, LlamaAttention)
    ]
    assert attention_modules
    assert all(module.attention_dropout == 0.0 for module in attention_modules)
    assert loaded.reference is not loaded.policy
    assert loaded.reference.training is False
    assert all(not parameter.requires_grad for parameter in loaded.reference.parameters())
    initial = {key: value.detach().clone() for key, value in loaded.policy.state_dict().items()}
    for key, value in loaded.reference.state_dict().items():
        assert torch.equal(value, initial[key]), key

    loaded.policy.train()
    agreed = loaded.policy(input_ids=probe).logits
    assert torch.equal(agreed, loaded.policy(input_ids=probe).logits)

    messages = [{"role": "user", "content": "ping"}]
    chosen = collate_chat_completions(
        loaded.tokenizer,
        [messages],
        ["pong"],
        max_length=32,
        pad_token_id=loaded.pad_token_id,
    )
    rejected = collate_chat_completions(
        loaded.tokenizer,
        [messages],
        ["no"],
        max_length=32,
        pad_token_id=loaded.pad_token_id,
    )
    assert int(chosen["completion_mask"].sum()) > 0
    assert int(rejected["completion_mask"].sum()) > 0
    dpo = DPOTrainer(
        config,
        policy_model=loaded.policy,
        reference_model=loaded.reference,
        tokenizer=loaded.tokenizer,
    )
    dpo_metrics = dpo.train_token_step(
        chosen["input_ids"],
        chosen["attention_mask"],
        chosen["completion_mask"],
        rejected["input_ids"],
        rejected["attention_mask"],
        rejected["completion_mask"],
    )
    assert dpo_metrics.dpo_loss == pytest.approx(math.log(2), abs=1e-6)
    assert dpo_metrics.margin_mean == pytest.approx(0.0, abs=1e-6)
    for key, value in loaded.reference.state_dict().items():
        assert torch.equal(value, initial[key]), key

    fresh = load_policy(config.model, local_files_only=True)
    row = collate_chat_completions(
        fresh.tokenizer,
        [messages],
        ["pong"],
        max_length=32,
        pad_token_id=fresh.pad_token_id,
    )
    ids = row["input_ids"]
    attention = row["attention_mask"]
    prompt_lengths = row["prompt_lengths"]
    response_lengths = attention.sum(dim=1) - prompt_lengths
    assert int(response_lengths.min()) >= 1
    fresh.policy.eval()
    with torch.no_grad():
        logits = fresh.policy(input_ids=ids, attention_mask=attention).logits
        old_log_probs = gather_logprobs(logits, ids)
    value = _Value(int(fresh.policy.config.vocab_size))
    optimizer = AdamW(
        list(fresh.policy.parameters()) + list(value.parameters()),
        lr=config.optimization.learning_rate,
    )
    ppo = PPOTrainer(config, fresh.policy, value, fresh.reference, optimizer)
    seen: dict[str, torch.Tensor] = {}
    real_loss = ppo.compute_policy_loss

    def spy(
        log_probs_new: torch.Tensor,
        log_probs_old: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss, ratio = real_loss(log_probs_new, log_probs_old, advantages, mask)
        assert mask is not None
        seen["ratio"] = ratio.detach()
        seen["mask"] = mask.detach()
        return loss, ratio

    ppo.compute_policy_loss = spy
    batch, width = ids.shape
    ppo_metrics = ppo.train_step(
        {
            "input_ids": ids,
            "rewards": torch.zeros(batch, width),
            "values": torch.zeros(batch, width),
            "dones": torch.zeros(batch, width),
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "padding_side": "right",
            "temperature": config.alignment.temperature,
        },
        old_log_probs,
    )
    mask = seen["mask"].bool()
    assert int(mask.sum()) > 0
    assert torch.equal(seen["ratio"][mask], torch.ones(int(mask.sum())))
    assert ppo_metrics.kl_divergence == 0.0


@pytest.mark.slow
def test_qwen25_instruct_turn_ends_with_im_end() -> None:
    """Qwen2.5-0.5B-Instruct ends a turn with ``<|im_end|>``.

    This downloads that model at one pinned revision. The default pytest
    command does not collect it. The loader has no branch on this string.
    """
    loaded = load_policy(
        ModelConfig(
            policy_model_id=_QWEN_ID,
            policy_model_revision=_QWEN_REVISION,
            dtype="float32",
        )
    )
    assert loaded.revision == _QWEN_REVISION
    assert loaded.tokenizer.convert_ids_to_tokens(loaded.eos_token_id) == "<|im_end|>"
    assert loaded.pad_token_id != loaded.eos_token_id
