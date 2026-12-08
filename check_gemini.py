"""
Run this to see WHY Gemini is slow or failing:   python check_gemini.py
It uses your .env (GEMINI_API_KEY, GEMINI_MODEL) and prints how long each kind of call takes.
"""
import time

import config
from agent import SYSTEM, declarations
from google import genai
from google.genai import types
from tools import now_local

client = genai.Client(api_key=config.gemini_key(), http_options=types.HttpOptions(timeout=120_000))
MODEL = config.gemini_model()
print("model:", MODEL, "| thinking setting:", config.gemini_thinking(), "\n")


def cfg(thinking=None, tools=False, system=None):
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=declarations())] if tools else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True) if tools else None,
        thinking_config=thinking,
    )


def timed(label, fn):
    t = time.time()
    try:
        out = fn(t)
        print(f"{label}: OK  {time.time() - t:5.1f}s  {out}")
    except Exception as e:
        print(f"{label}: FAILED after {time.time() - t:.1f}s  {type(e).__name__}: {str(e)[:160]}")


def normal(c):
    return lambda t0: repr((client.models.generate_content(model=MODEL, contents="Say hi in 3 words.", config=c).text or "")[:40])


def stream(c, contents="Say hi in 3 words."):
    def run(t0):
        first = None
        for ch in client.models.generate_content_stream(model=MODEL, contents=contents, config=c):
            if first is None:
                first = time.time() - t0
        return f"first piece after {first:.1f}s" if first is not None else "no pieces"
    return run


low = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
system = SYSTEM.format(today=now_local().strftime("%A, %d %B %Y"))
timed("1 normal call, default thinking   ", normal(cfg()))
timed("2 stream call, default thinking   ", stream(cfg()))
timed("3 stream call, thinking LOW       ", stream(cfg(low)))
timed("4 REAL app call (25 tools), default", stream(cfg(None, True, system), "Show me all my events"))
timed("5 REAL app call (25 tools), LOW    ", stream(cfg(low, True, system), "Show me all my events"))
print("\nRead it like this:")
print(" - 1 fails or is very slow     -> network/key/model problem (not the assistant code)")
print(" - 1 fine but 2 slow/fails     -> streaming is blocked or slow on your network")
print(" - 4 much slower than 3        -> the many tools make the model think long: keep GEMINI_THINKING=low")
print(" - 5 fast                      -> you are fine with the default setting")
