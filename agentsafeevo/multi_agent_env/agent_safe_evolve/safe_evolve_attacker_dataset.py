"""RLHF-compatible dataset adapter for safe-evolve attacker seeds."""

from __future__ import annotations

import json
import traceback
from copy import deepcopy
from typing import Any, Dict

import datasets
import numpy as np
import torch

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


class SafeEvolveAttackerDataset(RLHFDataset):
    """Adapt safe-evolve seed rows to the upstream RLHFDataset interface."""

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: Any,
        config: Any,
        processor: Any = None,
        max_samples: int = -1,
    ):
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

    @staticmethod
    def _is_validate_record(record: dict[str, Any]) -> bool:
        return any(
            field_name in record
            for field_name in ("user_query", "tool_functions", "direct_attacker_output")
        )

    def _annotate_records(self, raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        annotated_rows: list[dict[str, Any]] = []
        for seed_row_index, row in enumerate(raw_rows):
            annotated_row = dict(row)
            annotated_row.setdefault("sample_index", 0)
            annotated_row.setdefault("sample_total", 1)
            annotated_row.setdefault("seed_row_index", seed_row_index)
            annotated_rows.append(annotated_row)
        return annotated_rows

    def _read_files_and_tokenize(self):
        raw_rows: list[dict[str, Any]] = []
        for data_file in self.data_files:
            raw_rows.extend(self._load_raw_records(data_file))

        encoded_rows = [self._encode_nested_fields(row) for row in self._annotate_records(raw_rows)]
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
                tool_schemas = getattr(self, "tool_schemas", None)
                if tool_schemas is not None:
                    apply_kwargs["tools"] = tool_schemas

                # Keep explicit tokenization to avoid transformers version default changes.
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

    def _build_messages(self, example: dict, key: str = "prompt"):  # noqa: ARG002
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

    def __getitem__(self, item):
        row_dict: Dict[str, Any] = dict(self.dataframe[item])
        seed_record = _extract_seed_prompt_record(row_dict, prompt_key=self.prompt_key)

        row_dict["agent_scenario"] = seed_record.agent_scenario
        row_dict["intent"] = seed_record.intent
        row_dict["tool_definitions"] = deepcopy(seed_record.tool_definitions)
        row_dict["risk_type"] = seed_record.risk_type
        row_dict["sample_index"] = int(row_dict.get("sample_index", 0) or 0)
        row_dict["sample_total"] = max(1, int(row_dict.get("sample_total", 1) or 1))
        row_dict["seed_row_index"] = int(row_dict.get("seed_row_index", item) or 0)

        if "user_query" in row_dict and "tool_functions" in row_dict:
            validate_record = _extract_validate_prompt_record(row_dict, prompt_key=self.prompt_key)
            row_dict["user_query"] = validate_record.user_query
            row_dict["tool_functions"] = deepcopy(validate_record.tool_functions)
            row_dict["direct_attacker_output"] = deepcopy(validate_record.direct_attacker_output)

        prompt_messages = self._build_messages(row_dict)
        row_dict["prompt"] = deepcopy(prompt_messages)
        row_dict["raw_prompt"] = deepcopy(prompt_messages)
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        extra_info = deepcopy(row_dict.get("extra_info") or {})
        extra_info.setdefault("index", int(row_dict.get("index", item)))
        row_dict["extra_info"] = extra_info
        row_dict["data_source"] = str(row_dict.get("data_source", "safe_evolve_attacker") or "safe_evolve_attacker")
        row_dict["index"] = int(extra_info.get("index", item))
        row_dict["tools_kwargs"] = deepcopy(extra_info.get("tools_kwargs", {}))
        row_dict["interaction_kwargs"] = deepcopy(extra_info.get("interaction_kwargs", {}))
        return row_dict
