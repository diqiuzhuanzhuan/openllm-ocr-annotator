# SPDX-FileCopyrightText: 2025 Loong Ma
# SPDX-License-Identifier: MIT

import os
from unittest.mock import MagicMock, patch

import litellm
import pytest
from datasets import Dataset

from openllm_ocr_annotator.config.config_manager import AnnotatorConfig
from openllm_ocr_annotator.pipeline.curator_processor import (
    CuratorAnnotatorProcessor,
    CuratorVisionLLM,
    _merged_backend_params,
    _merged_generation_params,
    _provider_credentials,
)
from openllm_ocr_annotator.utils.prompt_manager import PromptManager


def _config(**kwargs):
    defaults = dict(
        name="curator_test",
        type="curator",
        task="vision_extraction",
        model="gpt-4o-mini",
        max_tokens=1000,
        temperature=None,
        num_samples=1,
    )
    defaults.update(kwargs)
    return AnnotatorConfig(**defaults)


@pytest.mark.parametrize(
    ("model", "base_url", "expected_key"),
    [
        ("openai/google/gemini-flash", None, "gemini-key"),
        ("openai/google/gemini-flash", "https://gateway.example/v1", "gemini-key"),
        ("openai/google/gemini-flash", "https://other.example/v1", "openai-key"),
        ("openai/gpt-model", "https://gateway.example/v1", "openai-key"),
        ("openai/Qwen/Qwen-model", "http://127.0.0.1:8980/v1", "EMPTY"),
        ("openai/Qwen/Qwen-model", "https://other.example/v1", "openai-key"),
    ],
)
def test_provider_credentials_are_scoped(monkeypatch, model, base_url, expected_key):
    monkeypatch.setenv("GEMINI_API_BASE", "https://gateway.example/v1/")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_base", "https://openai.example/v1")

    config = _config(model=model, base_url=base_url)
    resolved_base_url = _merged_backend_params(config)["base_url"]
    assert resolved_base_url == (base_url or os.environ["GEMINI_API_BASE"])

    with _provider_credentials(config):
        assert os.environ["OPENAI_API_KEY"] == expected_key
        if expected_key != "openai-key":
            litellm.api_base = resolved_base_url

    assert os.environ["OPENAI_API_KEY"] == "openai-key"
    assert litellm.api_base == "https://openai.example/v1"


def test_prompt_directory_preserves_message_roles_and_image_order(tmp_path):
    (tmp_path / "system.txt").write_text("Return JSON.", encoding="utf-8")
    (tmp_path / "user.txt").write_text("Read the name.\n", encoding="utf-8")
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"test image")
    llm = CuratorVisionLLM.__new__(CuratorVisionLLM)
    llm.prompt_manager = PromptManager(tmp_path)
    llm.annotator_type = "curator"
    llm.task = "vision_extraction"

    system_message, user_message = llm.prompt({"image_path": str(image)})

    assert system_message == {"role": "system", "content": "Return JSON."}
    assert user_message == {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,dGVzdCBpbWFnZQ=="},
            },
            {"type": "text", "text": "Read the name.\n"},
        ],
    }


def test_save_response_dataset_uses_legacy_single_sample_layout(tmp_path):
    processor = CuratorAnnotatorProcessor.__new__(CuratorAnnotatorProcessor)
    processor.config = _config()
    processor.num_samples = 1
    processor.model_dir = tmp_path / "curator_test" / "gpt-4o-mini"

    dataset = Dataset.from_list(
        [
            {
                "stem": "a",
                "filename": "a.jpg",
                "image_path": str(tmp_path / "a.jpg"),
                "sample_id": 0,
                "result": '{"fields": []}',
            }
        ]
    )

    processor._save_response_dataset(dataset)

    result_path = processor.model_dir / "a.json"
    assert result_path.exists()
    assert '"fields": []' in result_path.read_text()


def test_run_calls_curator_llm_with_dataset_and_working_dir(tmp_path):
    img = tmp_path / "a.jpg"
    img.touch()
    config = _config(curator_working_dir=str(tmp_path / "curator-cache"))
    processor = CuratorAnnotatorProcessor(config, tmp_path)

    response = Dataset.from_list(
        [
            {
                "stem": "a",
                "filename": "a.jpg",
                "image_path": str(img),
                "sample_id": 0,
                "result": '{"fields": []}',
            }
        ]
    )
    llm = MagicMock(return_value=response)

    with patch.object(processor, "_create_llm", return_value=llm):
        processor.run([img])

    called_dataset = llm.call_args.args[0]
    assert len(called_dataset) == 1
    assert llm.call_args.kwargs["working_dir"] == str(tmp_path / "curator-cache")
    assert (tmp_path / "curator_test" / "gpt-4o-mini" / "a.json").exists()


def test_task_num_samples_overrides_annotator_default(tmp_path):
    processor = CuratorAnnotatorProcessor(
        _config(num_samples=1), tmp_path, num_samples=2
    )

    assert processor.num_samples == 2


def test_curator_params_prefer_nested_provider_config():
    config = _config(
        model="gpt-4o",
        max_tokens=1000,
        tpm=100,
        backend_params={
            "require_all_responses": False,
            "max_tokens_per_minute": 8_000_000,
        },
        generation_params={"max_tokens": 4096},
    )

    backend_params = _merged_backend_params(config)
    generation_params = _merged_generation_params(config)

    assert backend_params["require_all_responses"] is False
    assert backend_params["max_tokens_per_minute"] == 8_000_000
    assert generation_params["max_tokens"] == 4096


def test_curator_uses_configured_rate_limits_without_startup_request(tmp_path):
    config = _config(
        model="openai/google/gemini-flash",
        backend="litellm",
        backend_params={
            "max_requests_per_minute": 60,
            "max_tokens_per_minute": 60000,
        },
    )
    processor = CuratorAnnotatorProcessor(config, tmp_path)

    with patch.object(litellm, "completion") as completion:
        request_processor = processor._create_llm()._request_processor

    completion.assert_not_called()
    assert request_processor.max_requests_per_minute == 60
    assert request_processor.max_tokens_per_minute == 60000
