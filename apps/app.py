# SPDX-FileCopyrightText: 2025 Loong Ma
# SPDX-License-Identifier: MIT

import logging

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig

from openllm_ocr_annotator.config.config_manager import (
    AnnotatorConfigManager,
    register_config_store,
)
from openllm_ocr_annotator.pipeline import run_batch_annotation


register_config_store()


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    load_dotenv()
    logging.getLogger("litellm").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    config_manager = AnnotatorConfigManager.from_omegaconf(config)

    for task in config_manager.get_task_runs():
        run_batch_annotation(
            task_config=task,
            dataset_config=task.dataset,
            annotator_configs=[
                annotator for annotator in task.annotators if annotator.enabled
            ],
            ensemble_config=task.ensemble,
            format=task.ensemble.output_format,
            max_files=task.max_files,
            create_dataset=task.dataset.enabled,
            dataset_split_ratio=task.dataset.split_ratio,
            num_samples=task.num_samples,
        )


if __name__ == "__main__":
    main()
