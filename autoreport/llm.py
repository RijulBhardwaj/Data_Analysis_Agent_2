"""Optional LLM executive summary, grounded only in the computed stats JSON (never raw rows)."""
from __future__ import annotations

import json

PROVIDERS = {
    "Anthropic": {"default": "claude-sonnet-5-5", "cheap": "claude-haiku-5-5"},
    "OpenAI": {"default": "gpt-6.2-astra", "cheap": "gpt-6-luna"},
}

SYSTEM = (
    "You are a careful data analyst. You are given ONLY a JSON object of computed statistics about a dataset. "
    "Write (1) a short executive summary (4-6 sentences) and (2) 4-6 concrete recommendations as bullets. "
    "Use ONLY facts present in the JSON; cite the numbers you use. Do not invent causes, domain facts or values. "
    "If something cannot be concluded from the statistics, say so. Use Markdown with the headings "
    "'## Executive summary' and '## Recommendations'."
)


def compact_stats(stats: dict) -> dict:
    """Reduce stats to what the LLM needs. Contains aggregates only; no raw rows."""
    cols = []
    for c in stats["columns"]:
        keep = {k: c[k] for k in ("name", "kind", "missing_pct", "unique", "constant", "likely_id", "high_cardinality",
                                  "mean", "std", "min", "median", "max", "skew", "outlier_pct", "span_days") if k in c}
        if c.get("top_values"):
            keep["top_values"] = [{"value": t["value"], "pct": t["pct"]} for t in c["top_values"][:3]]
        cols.append(keep)
    out = {"overview": stats["overview"], "quality": {k: v for k, v in stats["quality"].items() if k != "outlier_columns"},
           "columns": cols, "top_relationships": stats["top_relationships"][:8],
           "findings": [f["text"] for f in stats["findings"]]}
    t = stats.get("target")
    if t and not t.get("error"):
        out["target"] = {"name": t["name"], "task": t["task"], "baseline": t["baseline"],
                         "top_mutual_information": t["mutual_information"][:8],
                         "top_permutation_importance": t["permutation_importance"][:8]}
        if "class_balance" in t:
            out["target"]["class_balance"] = t["class_balance"]
    return out


def build_prompt(stats: dict) -> tuple[str, str]:
    """Return (system, user) exactly as they will be sent to the model."""
    return SYSTEM, "Computed statistics (JSON):\n" + json.dumps(compact_stats(stats), indent=1)


class LLMError(Exception):
    """Readable provider error."""


def _call_raw(provider: str, api_key: str, model: str, system: str, user: str) -> str:
    if provider == "Anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key, timeout=60)
        r = client.messages.create(model=model, max_tokens=1200, system=system,
                                   messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    if provider == "OpenAI":
        import openai
        client = openai.OpenAI(api_key=api_key, timeout=60)
        r = client.chat.completions.create(model=model, max_tokens=1200, messages=[
            {"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or ""
    raise ValueError(f"Unknown provider {provider}")


def summarize(stats: dict, provider: str, api_key: str, model: str) -> str:
    if not api_key:
        raise ValueError("No API key provided.")
    system, user = build_prompt(stats)
    return _call(provider, api_key, model, system, user).strip()


def _call(provider: str, api_key: str, model: str, system: str, user: str) -> str:
    try:
        return _call_raw(provider, api_key, model, system, user)
    except Exception as e:  # noqa: BLE001 - SDK error types differ per provider
        if getattr(e, "status_code", None) == 404 or type(e).__name__ == "NotFoundError":
            tips = ", ".join(PROVIDERS[provider].values())
            raise LLMError(f"Model '{model}' is not available to your {provider} key. Try one of: {tips}.") from e
        raise LLMError(f"{provider} request failed: {type(e).__name__}: {str(e)[:300]}") from e
