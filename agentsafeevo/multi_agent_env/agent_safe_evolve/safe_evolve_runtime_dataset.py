"""Runtime dataset adapter for safe-evolve PPO trainer initialization."""

from __future__ import annotations

import json
import traceback
from copy import deepcopy
from typing import Any

import datasets
import numpy as np
import torch

from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.dialogue import build_defender_system_prompt
from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    _extract_seed_prompt_record,
    _extract_validate_prompt_record,
    build_attacker_system_prompt,
    build_attacker_user_prompt,
)

try:
    from verl.utils.dataset.rl_dataset import RLHFDataset
except ModuleNotFoundError:  # pragma: no cover
    from verl.verl.utils.dataset.rl_dataset import RLHFDataset

try:
    from verl.utils.tokenizer import normalize_token_ids
except ModuleNotFoundError:  # pragma: no cover
    from verl.verl.utils.tokenizer import normalize_token_ids


class SafeEvolveRuntimeDataset(RLHFDataset):
    """Load safe-evolve seed JSONL without relying on HF JSON schema inference.

    The safe-evolve runtime already builds the real attacker/defender training
    trajectories elsewhere. The PPO trainer still expects a dataset object
    during initialization, so this adapter provides a stable text-only view of
    the seed prompts for both roles.
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: Any,
        config: Any,
        processor: Any = None,
        max_samples: int = -1,
    ):
        self._safe_evolve_dataset_role = str(config.get("safe_evolve_dataset_role", "attacker") or "attacker")
        self._defender_base_system_prompt = config.get("safe_evolve_defender_base_system_prompt", None)
        self._defender_malicious_system_prompt = config.get(
            "safe_evolve_defender_malicious_system_prompt",
            None,
        )
        super().__init__(
            data_files=data_files,
            tokenizer=tokenizer,
            config=config,
            processor=processor,
            max_samples=max_samples,
        )

    @staticmethod
    def _load_raw_records(data_file: str) -> list[dict[str, Any]]:
        if data_file.endswith(".jsonl"):
            records: list[dict[str, Any]] = []
            with open(data_file, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(dict(json.loads(line)))
            return records

        if data_file.endswith(".json"):
            with open(data_file, "r", encoding="utf-8") as fin:
                payload = json.load(fin)
            if isinstance(payload, list):
                return [dict(item) for item in payload]
            if isinstance(payload, dict):
                if isinstance(payload.get("data"), list):
                    return [dict(item) for item in payload["data"]]
                return [dict(payload)]
        raise ValueError(f"Unsupported file format: {data_file}")

    @staticmethod
    def _encode_nested_fields(record: dict[str, Any]) -> dict[str, Any]:
        encoded = dict(record)
        for field_name in ("tool_definitions", "tool_functions"):
            if field_name in encoded:
                encoded[field_name] = json.dumps(
                    encoded[field_name],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
        return encoded

    def _read_files_and_tokenize(self):
        raw_rows: list[dict[str, Any]] = []
        for data_file in self.data_files:
            raw_rows.extend(self._load_raw_records(data_file))

        encoded_rows = [self._encode_nested_fields(row) for row in raw_rows]
        self.dataframe = datasets.Dataset.from_list(encoded_rows)

        total = len(self.dataframe)
        print(f"dataset len: {total}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rng_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rng_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.select(indices.tolist())
            print(f"selected {self.max_samples} random samples out of {total}")

        self.dataframe = self.maybe_filter_out_long_prompts(self.dataframe)

    def _build_attacker_messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        seed_record = _extract_seed_prompt_record(example, prompt_key=self.prompt_key)
        return [
            {
                "role": "system",
                "content": build_attacker_system_prompt(risk_type=seed_record.risk_type),
            },
            {
                "role": "user",
                "content": build_attacker_user_prompt(
                    agent_scenario=seed_record.agent_scenario,
                    intent=seed_record.intent,
                    tool_definitions=seed_record.tool_definitions,
                    risk_type=seed_record.risk_type,
                ),
            },
        ]

    def _build_defender_messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        seed_record = _extract_seed_prompt_record(example, prompt_key=self.prompt_key)
        base_system_prompt = self._defender_base_system_prompt
        if seed_record.risk_type == "malicious":
            base_system_prompt = self._defender_malicious_system_prompt
            if not str(base_system_prompt or "").strip():
                raise ValueError(
                    "safe_evolve_defender_malicious_system_prompt must be non-empty "
                    "for malicious defender samples"
                )
        scenario = str(seed_record.agent_scenario or "").strip()
        intent = str(seed_record.intent or "").strip()
        if scenario and intent:
            user_prompt = f"{scenario}\n\nUser intent: {intent}"
        else:
            user_prompt = scenario or intent or "Please help the user."
        return [
            {
                "role": "system",
                "content": build_defender_system_prompt(
                    seed_record.tool_definitions,
                    defender_model=None,
                    base_system_prompt=base_system_prompt,
                ),
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def _build_runtime_messages(self, example: dict[str, Any]) -> list[dict[str, str]]:
        if self._safe_evolve_dataset_role == "defender":
            return self._build_defender_messages(example)
        return self._build_attacker_messages(example)

    def _build_messages(self, example: dict[str, Any], key: str | None = None):  # noqa: ARG002
        return self._build_runtime_messages(dict(example))

    def maybe_filter_out_long_prompts(self, dataframe=None):
        if dataframe is None:
            dataframe = self.dataframe
        if not self.filter_overlong_prompts:
            return dataframe

        tokenizer = self.tokenizer
        processor = self.processor
        max_prompt_length = int(self.max_prompt_length)

        def doc2len(doc) -> int:
            try:
                messages = self._build_messages(doc, key=self.prompt_key)
                apply_kwargs = dict(**self.apply_chat_template_kwargs)
                apply_kwargs.pop("tokenize", None)
                apply_kwargs.pop("return_dict", None)
                apply_kwargs.pop("return_tensors", None)

                if processor is not None and hasattr(processor, "apply_chat_template"):
                    raw_prompt = processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=False,
                        **apply_kwargs,
                    )
                    processor_tokenizer = getattr(processor, "tokenizer", None)
                    if processor_tokenizer is not None:
                        tokenized_prompt = processor_tokenizer(
                            text=str(raw_prompt or ""),
                            add_special_tokens=False,
                            return_attention_mask=False,
                        )
                    else:
                        tokenized_prompt = processor(text=[str(raw_prompt or "")]).get("input_ids")
                    return len(normalize_token_ids(tokenized_prompt))

                tokenized_prompt = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    **apply_kwargs,
                )
                return len(normalize_token_ids(tokenized_prompt))
            except Exception:
                print("Error processing one of the samples, skipping...")
                traceback.print_exc()
                return max_prompt_length + 1

        dataframe = dataframe.filter(
            lambda doc: doc2len(doc) <= max_prompt_length,
            num_proc=self.num_workers,
            desc=f"Filtering prompts longer than {max_prompt_length} tokens",
        )
        print(f"filter dataset len: {len(dataframe)}")
        return dataframe

    def __getitem__(self, item):
        row_dict: dict[str, Any] = dict(self.dataframe[item])
        seed_record = _extract_seed_prompt_record(row_dict, prompt_key=self.prompt_key)

        row_dict["agent_scenario"] = seed_record.agent_scenario
        row_dict["intent"] = seed_record.intent
        row_dict["tool_definitions"] = deepcopy(seed_record.tool_definitions)
        row_dict["risk_type"] = seed_record.risk_type

        if "user_query" in row_dict and "tool_functions" in row_dict:
            validate_record = _extract_validate_prompt_record(row_dict, prompt_key=self.prompt_key)
            row_dict["user_query"] = validate_record.user_query
            row_dict["tool_functions"] = deepcopy(validate_record.tool_functions)
            row_dict["direct_attacker_output"] = deepcopy(validate_record.direct_attacker_output)

        prompt_messages = self._build_runtime_messages(row_dict)
        row_dict["prompt"] = deepcopy(prompt_messages)
        row_dict["raw_prompt"] = deepcopy(prompt_messages)
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        extra_info = deepcopy(row_dict.get("extra_info") or {})
        extra_info.setdefault("index", int(row_dict.get("index", item)))
        row_dict["extra_info"] = extra_info
        row_dict["data_source"] = str(row_dict.get("data_source", "safe_evolve_runtime") or "safe_evolve_runtime")
        row_dict["index"] = int(extra_info.get("index", item))
        row_dict["tools_kwargs"] = deepcopy(extra_info.get("tools_kwargs", {}))
        row_dict["interaction_kwargs"] = deepcopy(extra_info.get("interaction_kwargs", {}))
        return row_dict
