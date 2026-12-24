"""Unit tests for configuration engine (src/rlpost/config.py).

Tests validate:
- YAML loading and parsing
- Configuration object creation (toy, default, custom)
- JSON serialization/deserialization
- Field validation (type hints, constraints)
- Configuration consistency
"""

import json
import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from rlpost.config import (
    HH_RLHF_DATASET,
    HH_RLHF_HELD_OUT_SIZE,
    HH_RLHF_REVISION,
    HH_RLHF_SLICE_SIZE,
    AlignmentConfig,
    DatasetConfig,
    ModelConfig,
    OptimizationConfig,
    TrainingConfig,
)


class TestModelConfig:
    """Tests for ModelConfig (model architecture and paths)."""

    def test_default_model_config(self) -> None:
        """Verify default ModelConfig can be instantiated."""
        config = ModelConfig()
        assert config.policy_model_id == "gpt2"
        assert config.policy_model_revision == ""
        assert not hasattr(config, "reference_model_id")

    def test_custom_model_config(self) -> None:
        """Verify custom ModelConfig values are set correctly."""
        config = ModelConfig(policy_model_id="example/model")
        assert config.policy_model_id == "example/model"

    def test_reference_model_id_is_rejected(self) -> None:
        """The reference is a frozen copy. A second model id is not a field."""
        with pytest.raises(ValidationError, match="reference_model_id"):
            ModelConfig(policy_model_id="gpt2", reference_model_id="gpt2")

    def test_model_config_json_serialization(self) -> None:
        """Verify ModelConfig can be serialized and deserialized as JSON."""
        config1 = ModelConfig(
            policy_model_id="gpt2-medium",
        )
        json_str = config1.to_json_str()
        config2 = ModelConfig.from_json_str(json_str)

        assert config2.policy_model_id == "gpt2-medium"

    def test_revision_and_dtype_defaults(self) -> None:
        """The pin is empty until a loader is given a commit SHA."""
        config = ModelConfig()
        assert config.policy_model_revision == ""
        assert config.dtype == "float32"

    def test_dtype_rejects_an_unknown_name(self) -> None:
        """dtype is the name load_policy passes to from_pretrained."""
        with pytest.raises(ValidationError):
            ModelConfig(dtype="float64")


class TestOptimizationConfig:
    """Tests for OptimizationConfig (optimizer and learning rate settings)."""

    def test_default_optimization_config(self) -> None:
        """Verify default OptimizationConfig values."""
        config = OptimizationConfig()
        assert config.learning_rate == 1e-5
        assert config.weight_decay == 0.01
        assert config.max_grad_norm == 1.0
        assert config.gradient_accumulation_steps == 1

    def test_learning_rate_validation(self) -> None:
        """Verify learning rate must be positive."""
        with pytest.raises(ValueError):
            OptimizationConfig(learning_rate=0.0)
        with pytest.raises(ValueError):
            OptimizationConfig(learning_rate=-1e-5)

    def test_weight_decay_allows_zero(self) -> None:
        """0 is legal. A negative weight decay is not."""
        assert OptimizationConfig(weight_decay=0.0).weight_decay == 0.0
        with pytest.raises(ValueError):
            OptimizationConfig(weight_decay=-0.01)

    def test_gradient_accumulation_steps_is_an_int_at_least_one(self) -> None:
        """A bool is an int subclass and is not a step count."""
        assert OptimizationConfig(gradient_accumulation_steps=2).gradient_accumulation_steps == 2
        with pytest.raises(ValueError):
            OptimizationConfig(gradient_accumulation_steps=0)
        with pytest.raises(ValueError, match="int"):
            OptimizationConfig(gradient_accumulation_steps=True)
        with pytest.raises(ValueError, match="int"):
            OptimizationConfig(gradient_accumulation_steps=1.5)


class TestAlignmentConfig:
    """Tests for AlignmentConfig (RLHF/DPO hyperparameters)."""

    def test_default_alignment_config(self) -> None:
        """Verify default AlignmentConfig values."""
        config = AlignmentConfig()
        assert config.ppo_epsilon == 0.2
        assert config.target_kl == 0.1
        assert config.gamma == 0.99
        assert config.gae_lambda == 0.95

    def test_ppo_epsilon_validation(self) -> None:
        """Verify PPO epsilon is bounded [0, 1]."""
        with pytest.raises(ValueError):
            AlignmentConfig(ppo_epsilon=-0.1)
        with pytest.raises(ValueError):
            AlignmentConfig(ppo_epsilon=1.5)

        config = AlignmentConfig(ppo_epsilon=0.15)
        assert config.ppo_epsilon == 0.15

    def test_gamma_lambda_validation(self) -> None:
        """Verify discount factor and GAE lambda are bounded [0, 1]."""
        config = AlignmentConfig(gamma=0.99, gae_lambda=0.95)
        assert config.gamma == 0.99
        assert config.gae_lambda == 0.95

        with pytest.raises(ValueError):
            AlignmentConfig(gamma=1.5)
        with pytest.raises(ValueError):
            AlignmentConfig(gae_lambda=-0.1)

    def test_target_kl_positive(self) -> None:
        """Verify target KL is positive."""
        with pytest.raises(ValueError):
            AlignmentConfig(target_kl=0.0)
        with pytest.raises(ValueError):
            AlignmentConfig(target_kl=-0.1)

    def test_dpo_beta_positive(self) -> None:
        """dpo_beta is its own field and must be > 0. It is not kl_coefficient."""
        config = AlignmentConfig()
        assert config.dpo_beta == 0.1
        assert config.kl_coefficient == 0.1

        config = AlignmentConfig(dpo_beta=0.5, kl_coefficient=0.05)
        assert config.dpo_beta == 0.5
        assert config.kl_coefficient == 0.05

        with pytest.raises(ValueError):
            AlignmentConfig(dpo_beta=0.0)
        with pytest.raises(ValueError):
            AlignmentConfig(dpo_beta=-0.1)

        config = AlignmentConfig()
        with pytest.raises(ValueError):
            config.dpo_beta = 0.0

    def test_kl_estimator_is_k1_k2_or_k3(self) -> None:
        """kl_estimator names the PPO penalty. The loss default is k2."""
        config = AlignmentConfig()
        assert config.kl_estimator == "k2"
        assert config.kl_coefficient == 0.1

        for name in ("k2", "k3"):
            config = AlignmentConfig(kl_estimator=name)
            assert config.kl_estimator == name

        with pytest.raises(ValueError, match="k1 cannot be the PPO loss term"):
            AlignmentConfig(kl_estimator="k1")
        config = AlignmentConfig()
        with pytest.raises(ValueError, match="k1 cannot be the PPO loss term"):
            config.kl_estimator = "k1"

        with pytest.raises(ValueError):
            AlignmentConfig(kl_estimator="k4")
        config = AlignmentConfig()
        with pytest.raises(ValueError):
            config.kl_estimator = "full"

    def test_value_clip_optional_and_non_negative(self) -> None:
        """value_clip is its own field. None is unclipped. A set radius is >= 0."""
        config = AlignmentConfig()
        assert config.value_clip is None
        assert config.ppo_epsilon == 0.2

        config = AlignmentConfig(value_clip=0.0, ppo_epsilon=0.2)
        assert config.value_clip == 0.0
        config = AlignmentConfig(value_clip=0.3, ppo_epsilon=0.1)
        assert config.value_clip == 0.3
        assert config.ppo_epsilon == 0.1

        with pytest.raises(ValueError):
            AlignmentConfig(value_clip=-0.1)
        config = AlignmentConfig()
        with pytest.raises(ValueError):
            config.value_clip = -0.2
        config.value_clip = None
        assert config.value_clip is None

    def test_temperature_positive(self) -> None:
        """temperature divides sampling logits and the PPO log-prob gather. It is not dpo_beta."""
        config = AlignmentConfig()
        assert config.temperature == 1.0
        assert config.dpo_beta == 0.1

        config = AlignmentConfig(temperature=0.5, dpo_beta=0.2)
        assert config.temperature == 0.5
        assert config.dpo_beta == 0.2

        with pytest.raises(ValueError):
            AlignmentConfig(temperature=0.0)
        with pytest.raises(ValueError):
            AlignmentConfig(temperature=-1.0)
        config = AlignmentConfig()
        with pytest.raises(ValueError):
            config.temperature = 0.0


class TestDatasetConfig:
    """Tests for DatasetConfig (dataset and data loading)."""

    def test_default_dataset_config(self) -> None:
        """Verify default DatasetConfig values."""
        config = DatasetConfig()
        assert config.dataset_name == HH_RLHF_DATASET
        assert config.dataset_revision == HH_RLHF_REVISION
        assert config.dataset_split == "train"
        assert config.slice_size == HH_RLHF_SLICE_SIZE
        assert config.dev_size == 0
        assert config.held_out_size == HH_RLHF_HELD_OUT_SIZE
        assert config.batch_size == 32
        assert config.max_seq_length == 512
        assert config.preprocessing_num_workers == 4
        assert "dataset_size" not in DatasetConfig.model_fields

    def test_slice_and_held_out_sizes_are_at_least_one(self) -> None:
        """Both draws are required sizes. Zero and negative are rejected."""
        assert DatasetConfig(slice_size=4).slice_size == 4
        assert DatasetConfig(held_out_size=2).held_out_size == 2
        with pytest.raises(ValueError):
            DatasetConfig(slice_size=0)
        with pytest.raises(ValueError):
            DatasetConfig(slice_size=-3)
        with pytest.raises(ValueError):
            DatasetConfig(held_out_size=0)
        with pytest.raises(ValueError):
            DatasetConfig(held_out_size=-1)

    def test_dev_size_defaults_to_zero_and_rejects_a_negative(self) -> None:
        """The dev split is optional. Zero keeps the train-then-held-out draw."""
        assert DatasetConfig().dev_size == 0
        assert DatasetConfig(dev_size=4).dev_size == 4
        with pytest.raises(ValueError):
            DatasetConfig(dev_size=-1)

    def test_batch_size_validation(self) -> None:
        """Verify batch size must be positive."""
        with pytest.raises(ValueError):
            DatasetConfig(batch_size=0)
        with pytest.raises(ValueError):
            DatasetConfig(batch_size=-8)

    def test_seq_length_validation(self) -> None:
        """Verify max sequence length must be positive."""
        with pytest.raises(ValueError):
            DatasetConfig(max_seq_length=0)

    def test_preprocessing_workers_are_non_negative(self) -> None:
        """The Hugging Face load uses this count. A negative count is rejected."""
        assert DatasetConfig(preprocessing_num_workers=0).preprocessing_num_workers == 0
        with pytest.raises(ValueError):
            DatasetConfig(preprocessing_num_workers=-1)


class TestTrainingConfig:
    """Tests for TrainingConfig (complete training configuration)."""

    def test_default_training_config(self) -> None:
        """Verify default TrainingConfig can be instantiated."""
        config = TrainingConfig()
        assert config.output_dir == "./outputs"
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.optimization, OptimizationConfig)
        assert isinstance(config.alignment, AlignmentConfig)
        assert isinstance(config.dataset, DatasetConfig)

    def test_training_config_nested_validation(self) -> None:
        """Verify nested config objects are validated."""
        config = TrainingConfig(
            model=ModelConfig(policy_model_id="distilgpt2"),
            optimization=OptimizationConfig(learning_rate=1e-4),
            alignment=AlignmentConfig(ppo_epsilon=0.15),
        )
        assert config.model.policy_model_id == "distilgpt2"
        assert config.optimization.learning_rate == 1e-4
        assert config.alignment.ppo_epsilon == 0.15

    def test_toy_mode_config(self) -> None:
        """Verify toy configuration uses small models."""
        config = TrainingConfig.toy_mode()
        assert config.model.policy_model_id == "distilgpt2"
        assert not hasattr(config.model, "reference_model_id")
        assert config.model.policy_model_revision == ""
        assert config.model.dtype == "float32"
        assert config.dataset.batch_size == 8
        assert config.dataset.dataset_name == HH_RLHF_DATASET
        assert config.dataset.dataset_revision == HH_RLHF_REVISION
        assert config.dataset.slice_size == HH_RLHF_SLICE_SIZE
        assert config.dataset.dev_size == 0
        assert config.dataset.held_out_size == HH_RLHF_HELD_OUT_SIZE
        assert config.dataset.max_seq_length == 256
        assert config.dataset.preprocessing_num_workers == 0
        assert not hasattr(config.dataset, "dataset_size")

    def test_default_config(self) -> None:
        """Verify default_config model id and output directory."""
        config = TrainingConfig.default_config()
        assert config.model.policy_model_id == "Qwen/Qwen2.5-0.5B-Instruct"
        assert config.model.policy_model_revision == "7ae557604adf67be50417f59c2c2f167def9a775"
        assert config.model.dtype == "float32"
        assert config.output_dir == "./outputs/rlpost_default_run"
        assert config.dataset.dataset_name == HH_RLHF_DATASET
        assert config.dataset.dataset_revision == HH_RLHF_REVISION
        assert config.dataset.slice_size == HH_RLHF_SLICE_SIZE
        assert config.dataset.dev_size == 0
        assert config.dataset.held_out_size == HH_RLHF_HELD_OUT_SIZE
        assert config.dataset.batch_size == 32
        assert config.dataset.max_seq_length == 512
        assert config.dataset.preprocessing_num_workers == 4
        assert not hasattr(config.dataset, "dataset_size")

    def test_config_yaml_loading(self) -> None:
        """Verify TrainingConfig can be loaded from YAML file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "config.yaml"
            config1 = TrainingConfig.toy_mode()
            config1.to_yaml(yaml_path)

            config2 = TrainingConfig.from_yaml(yaml_path)
            assert config2.model.policy_model_id == config1.model.policy_model_id
            assert config2.dataset.batch_size == config1.dataset.batch_size

    def test_config_yaml_loading_missing_file(self) -> None:
        """Verify FileNotFoundError is raised for missing YAML file."""
        with pytest.raises(FileNotFoundError):
            TrainingConfig.from_yaml("nonexistent.yaml")

    def test_config_yaml_loading_empty_file(self) -> None:
        """Verify ValueError is raised for empty YAML file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "empty.yaml"
            yaml_path.write_text("")

            with pytest.raises(ValueError, match="YAML file is empty"):
                TrainingConfig.from_yaml(yaml_path)

    def test_config_json_serialization(self) -> None:
        """Verify TrainingConfig can be serialized and deserialized as JSON."""
        config1 = TrainingConfig.toy_mode()
        json_str = config1.to_json_str()

        # Verify JSON is valid
        data = json.loads(json_str)
        assert data["model"]["policy_model_id"] == "distilgpt2"

        # Verify deserialization
        config2 = TrainingConfig.from_json_str(json_str)
        assert config2.model.policy_model_id == "distilgpt2"
        assert config2.dataset.batch_size == 8

    def test_config_json_file_save_load(self) -> None:
        """Verify TrainingConfig can be saved and loaded from JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "config.json"
            config1 = TrainingConfig.toy_mode()
            config1.to_json_file(json_path)

            config2 = TrainingConfig.from_json_file(json_path)
            assert config2.model.policy_model_id == config1.model.policy_model_id

    def test_config_seed_reproducibility(self) -> None:
        """Verify seed is preserved across serialization."""
        config1 = TrainingConfig.toy_mode()
        config1.seed = 123

        json_str = config1.to_json_str()
        config2 = TrainingConfig.from_json_str(json_str)

        assert config2.seed == 123


class TestConfigYAMLLoading:
    """Integration tests for YAML configuration loading."""

    def test_load_toy_yaml(self) -> None:
        """Verify toy.yaml can be loaded from configs directory."""
        toy_yaml_path = Path(__file__).parent.parent / "configs" / "toy.yaml"
        config = TrainingConfig.from_yaml(toy_yaml_path)
        assert config.model.policy_model_id == "distilgpt2"
        assert config.model.policy_model_revision == ""
        assert config.model.dtype == "float32"
        assert config.dataset.batch_size == 8
        assert config.alignment.kl_estimator == "k2"
        assert config.alignment.temperature == 1.0
        assert config.checkpoint_path is None
        assert config.dataset.dataset_name == HH_RLHF_DATASET
        assert config.dataset.dataset_revision == HH_RLHF_REVISION
        assert config.dataset.dataset_split == "train"
        assert config.dataset.slice_size == HH_RLHF_SLICE_SIZE
        assert config.dataset.dev_size == 0
        assert config.dataset.held_out_size == HH_RLHF_HELD_OUT_SIZE
        assert config.dataset.max_seq_length == 256
        assert config.dataset.preprocessing_num_workers == 0
        assert not hasattr(config.dataset, "dataset_size")

    def test_load_default_yaml(self) -> None:
        """Verify default.yaml can be loaded from configs directory."""
        default_yaml_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = TrainingConfig.from_yaml(default_yaml_path)
        assert config.model.policy_model_id == "Qwen/Qwen2.5-0.5B-Instruct"
        assert config.model.policy_model_revision == "7ae557604adf67be50417f59c2c2f167def9a775"
        assert config.model.dtype == "float32"
        assert config.optimization.learning_rate == 2e-5
        assert config.alignment.kl_estimator == "k2"
        assert config.alignment.temperature == 1.0
        assert config.checkpoint_path is None
        assert config.dataset.dataset_name == HH_RLHF_DATASET
        assert config.dataset.dataset_revision == HH_RLHF_REVISION
        assert config.dataset.dataset_split == "train"
        assert config.dataset.slice_size == HH_RLHF_SLICE_SIZE
        assert config.dataset.dev_size == 0
        assert config.dataset.held_out_size == HH_RLHF_HELD_OUT_SIZE
        assert config.dataset.batch_size == 32
        assert config.dataset.max_seq_length == 512
        assert config.dataset.preprocessing_num_workers == 4
        assert not hasattr(config.dataset, "dataset_size")

    def test_dataset_size_in_yaml_raises(self) -> None:
        """``dataset_size`` was removed. A YAML file that still sets it raises."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "old.yaml"
            path.write_text("dataset:\n  dataset_size: 100\n")
            with pytest.raises(ValidationError, match="dataset_size"):
                TrainingConfig.from_yaml(path)

    def test_reference_model_id_in_yaml_raises(self) -> None:
        """A second model id is not stored. The reference is a frozen copy."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "old.yaml"
            path.write_text("model:\n  reference_model_id: gpt2\n")
            with pytest.raises(ValidationError, match="reference_model_id"):
                TrainingConfig.from_yaml(path)

    def test_removed_field_in_yaml_raises(self) -> None:
        """A removed field is an error. It is not ignored."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "old.yaml"
            path.write_text("optimization:\n  warmup_ratio: 0.1\n")
            with pytest.raises(ValidationError, match="warmup_ratio"):
                TrainingConfig.from_yaml(path)

    def test_log_to_wandb_in_yaml_raises(self) -> None:
        """W&B logging was removed. A YAML that still sets it is an error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wandb.yaml"
            path.write_text("log_to_wandb: false\n")
            with pytest.raises(ValidationError, match="log_to_wandb"):
                TrainingConfig.from_yaml(path)
        with pytest.raises(ValidationError, match="log_to_wandb"):
            TrainingConfig(log_to_wandb=True)

    def test_typo_in_yaml_names_the_key(self) -> None:
        """A misspelled field raises, and the error names that key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "typo.yaml"
            path.write_text("optimization:\n  max_grad_nrom: 1.0\n")
            with pytest.raises(ValidationError, match="max_grad_nrom"):
                TrainingConfig.from_yaml(path)


class TestConfigConsistency:
    """Tests for configuration consistency and invariants."""

    def test_learning_rate(self) -> None:
        """Verify a set learning rate is stored."""
        config = TrainingConfig(
            optimization=OptimizationConfig(
                learning_rate=1e-4,
            )
        )
        assert config.optimization.learning_rate == 1e-4

    def test_alignment_and_optimization_consistency(self) -> None:
        """Verify alignment and optimization configs are compatible."""
        config = TrainingConfig(
            alignment=AlignmentConfig(ppo_epsilon=0.2),
            optimization=OptimizationConfig(max_grad_norm=0.0),
        )
        assert config.alignment.ppo_epsilon == 0.2
        assert config.optimization.max_grad_norm == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
