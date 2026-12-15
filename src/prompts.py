"""Prompt construction. Prompt versions are immutable once used for a reported number.

Selection protocol: candidate versions are compared on the VALIDATION split only; the chosen version
is frozen in configs/baseline.yaml (`prompt.version`) before any test evaluation.
"""

from __future__ import annotations

import json

SOURCE_LABELS = {"title": "Title", "brand": "Brand", "feature": "Feature", "description": "Description"}

SYSTEM_PROMPTS = {
    "v1": (
        "You are a product attribute extraction system. You read product listings and return a single "
        "JSON object that conforms exactly to the given JSON schema. You output only JSON."
    ),
    "v2": (
        "You extract product attributes from Amazon listings. Respond with exactly one JSON object and "
        "nothing else: no markdown, no code fences, no explanations."
    ),
}

USER_TEMPLATES = {
    "v1": (
        "Extract the requested attributes from the product listing.\n\n"
        "Product category: {category}\n"
        "Requested attributes: {keys}\n\n"
        "JSON schema:\n{schema}\n\n"
        "Rules:\n"
        "- Return one JSON object with exactly the requested attributes as keys, in the schema's order.\n"
        "- Each value is a list of strings copied verbatim from the listing (most salient first), or null.\n"
        "- Use null when the listing does not state the attribute. Do not guess or infer values that are "
        "not written in the text.\n"
        "- Do not add any other keys and do not output anything except the JSON object.\n\n"
        "Product listing:\n{text}"
    ),
}
USER_TEMPLATES["v2"] = USER_TEMPLATES["v1"]


def render_paragraphs(paragraphs: list[dict]) -> str:
    return "\n".join(f"{SOURCE_LABELS.get(p.get('source', ''), 'Text')}: {p['text']}" for p in paragraphs)


def serialize_target(target: dict) -> str:
    """SFT target serialisation. Default json.dumps separators (', ' / ': ') and sorted keys match the
    XGrammar grammar compiled with any_whitespace=False (see docs/FEASIBILITY.md section 4)."""
    return json.dumps({k: target[k] for k in sorted(target)}, ensure_ascii=False)


def build_messages(category: str, keys: list[str], schema: dict, text: str, version: str = "v1") -> list[dict]:
    keys = sorted(keys)
    user = USER_TEMPLATES[version].format(
        category=category, keys=", ".join(keys), schema=json.dumps(schema, ensure_ascii=False), text=text)
    return [{"role": "system", "content": SYSTEM_PROMPTS[version]}, {"role": "user", "content": user}]
