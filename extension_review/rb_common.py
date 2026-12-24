"""Shared helpers for the rebuttal analyses (judge 1 routed through OpenRouter)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_collect as C  # noqa: E402

JUDGE1_OR = "anthropic/claude-haiku-4.5"  # same model as claude-haiku-4-5-20251001
_client = None


def judge1(utterance, emotion):
    global _client
    from openai import OpenAI
    if _client is None:
        C.load_keys()
        _client = OpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"])
    prompt = C.JUDGE_TEMPLATE.format(utterance=utterance, emotion=emotion)
    r = _client.chat.completions.create(model=JUDGE1_OR, temperature=0.0, max_tokens=8,
                                        messages=[{"role": "user", "content": prompt}])
    raw = (r.choices[0].message.content or "").strip()
    return raw, C.parse_score(raw), getattr(r, "usage", None)
