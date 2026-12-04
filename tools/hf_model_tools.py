import math
from urllib.parse import quote

import requests
from smolagents import tool


@tool
def search_huggingface_models(
    query: str, pipeline_tag: str = "text-generation", limit: int = 5
) -> str:
    """Search public Hugging Face models by keyword and task.

    Args:
        query: Keyword to search for, such as "French" or "small".
        pipeline_tag: Hugging Face task tag, such as "text-generation".
        limit: Number of results to return, from 1 to 10.
    """
    query = query.strip()
    pipeline_tag = pipeline_tag.strip()
    if not query:
        raise ValueError("Search query must not be empty.")
    if not pipeline_tag:
        raise ValueError("Pipeline tag must not be empty.")
    if not 1 <= limit <= 10:
        raise ValueError("Limit must be between 1 and 10.")

    response = requests.get(
        "https://huggingface.co/api/models",
        params={
            "search": query,
            "pipeline_tag": pipeline_tag,
            "sort": "downloads",
            "direction": "-1",
            "limit": limit,
        },
        timeout=15,
    )
    response.raise_for_status()
    models = response.json()
    if not models:
        return f"No public models found for {query!r} with task {pipeline_tag!r}."

    results = []
    for model in models:
        license_name = next(
            (
                tag.split(":", 1)[1]
                for tag in model.get("tags", [])
                if tag.startswith("license:")
            ),
            "unknown",
        )
        results.append(
            f"- {model['id']} | downloads: {model.get('downloads', 'unknown')} "
            f"| likes: {model.get('likes', 'unknown')} | license: {license_name} "
            f"| https://huggingface.co/{model['id']}"
        )
    return "\n".join(results)


@tool
def get_huggingface_model_details(model_id: str) -> str:
    """Get public metadata for a Hugging Face model repository.

    Args:
        model_id: Model repository ID, such as "Qwen/Qwen2.5-7B-Instruct".
    """
    model_id = model_id.strip()
    if (
        not model_id
        or model_id.startswith("/")
        or model_id.endswith("/")
        or model_id.count("/") > 1
    ):
        raise ValueError("Provide a model ID such as 'organization/model-name'.")

    response = requests.get(
        f"https://huggingface.co/api/models/{quote(model_id, safe='/')}",
        params=[
            ("expand[]", field)
            for field in (
                "cardData",
                "safetensors",
                "downloads",
                "likes",
                "pipeline_tag",
                "library_name",
                "gated",
                "lastModified",
                "tags",
            )
        ],
        timeout=15,
    )
    response.raise_for_status()
    model = response.json()

    card_data = model.get("cardData") or {}
    tags = model.get("tags", [])
    license_name = card_data.get("license") or next(
        (
            tag.split(":", 1)[1]
            for tag in tags
            if tag.startswith("license:")
        ),
        "unknown",
    )
    parameter_count = (model.get("safetensors") or {}).get("total")
    parameter_summary = (
        f"{parameter_count / 1_000_000_000:.2f} billion"
        if parameter_count is not None
        else "not available in safetensors metadata"
    )
    gated_status = "yes" if model.get("gated") else "no"

    return (
        f"Model: {model['id']}\n"
        f"Task: {model.get('pipeline_tag') or 'not specified'}\n"
        f"Library: {model.get('library_name') or 'not specified'}\n"
        f"License: {license_name}\n"
        f"Downloads: {model.get('downloads', 'unknown')}\n"
        f"Likes: {model.get('likes', 'unknown')}\n"
        f"Gated: {gated_status}\n"
        f"Parameter count: {parameter_summary}\n"
        f"Last updated: {model.get('lastModified', 'unknown')}\n"
        f"Model card: https://huggingface.co/{model['id']}"
    )


@tool
def estimate_gpu_memory(parameters_billion: float, precision: str) -> str:
    """Estimate model-weight memory and a rough GPU-memory range.

    Args:
        parameters_billion: Model parameter count in billions, from model metadata.
        precision: Weight format: "fp32", "fp16", "bf16", "int8", or "int4".
    """
    if not math.isfinite(parameters_billion) or parameters_billion <= 0:
        raise ValueError("Parameter count must be a positive finite number.")

    bits_per_parameter = {
        "fp32": 32,
        "fp16": 16,
        "bf16": 16,
        "int8": 8,
        "int4": 4,
    }
    precision = precision.strip().lower()
    if precision not in bits_per_parameter:
        raise ValueError("Precision must be fp32, fp16, bf16, int8, or int4.")

    weight_memory_gb = parameters_billion * bits_per_parameter[precision] / 8
    practical_min_gb = weight_memory_gb * 1.25
    practical_max_gb = weight_memory_gb * 1.5
    return (
        f"For {parameters_billion:g}B parameters at {precision}: model weights "
        f"need about {weight_memory_gb:.1f} GB. A rough GPU-memory range is "
        f"{practical_min_gb:.1f}-{practical_max_gb:.1f} GB. This is only an "
        "estimate; actual use depends on quantization format, context length, "
        "batch size, and runtime overhead."
    )
