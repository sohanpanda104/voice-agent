"""Chat with Astrix's brain in text, without the mic, and see timings.

    venv-voice\\Scripts\\python.exe scripts\\check_brain.py
    venv-voice\\Scripts\\python.exe scripts\\check_brain.py "what's the weather in Pune today?"

Uses a throwaway memory file, so your real memory is never touched.
"""

import asyncio
import sys
import tempfile
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from openai import AsyncOpenAI

from astrix.brain import Brain
from astrix.config import settings
from astrix.memory import MemoryStore
from astrix.prompts import to_speakable

CONVERSATION = [
    "Hey Astrix! Remember that my favourite food is masala dosa.",
    "What's something fun to do in Bengaluru this weekend?",
    "Who won the last cricket world cup?",
    "What did I say my favourite food was?",
    "Explain compound interest in simple words.",
]


async def main() -> None:
    client = AsyncOpenAI(base_url=settings.llm_base_url, api_key="ollama")
    memory_file = Path(tempfile.mkdtemp()) / "memory.json"
    brain = Brain(MemoryStore.load(memory_file))
    messages = [{"role": "system", "content": brain.system_prompt()}]
    for question in sys.argv[1:] or CONVERSATION:
        messages.append({"role": "user", "content": question})
        started = perf_counter()
        messages, report = await brain.prepare_turn(messages)
        prep_ms = (perf_counter() - started) * 1000
        answer_started = perf_counter()
        first_token_ms, parts = None, []
        stream = await client.chat.completions.create(
            model=settings.llm_model, messages=messages, stream=True
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                first_token_ms = first_token_ms or (perf_counter() - answer_started) * 1000
                parts.append(delta)
        reply = "".join(parts)
        messages.append({"role": "assistant", "content": reply})
        print(f"You:  {question}")
        print(f"Astrix: {to_speakable(reply)}")
        print(
            f"      search={report.search_query!r} ({report.search_results} results) "
            f"remembered={report.remembered!r} | prep={prep_ms:.0f} ms "
            f"first_token={first_token_ms or 0:.0f} ms\n"
        )
    await brain.end_session(messages)
    print("Memory after the chat:", memory_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    asyncio.run(main())
