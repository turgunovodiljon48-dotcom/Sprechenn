"""Sprechen Mini App serveri: sahifani beradi + grammatika tekshiradi + ovozni matnga aylantiradi."""
import json
import os
import re

from aiohttp import web
from anthropic import AsyncAnthropic

claude = AsyncAnthropic()  # ANTHROPIC_API_KEY
MODEL = "claude-sonnet-4-6"
HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT = (
    "Sen nemis tili A2.1 oqituvchisisan. Talaba gapirdi, matn ovozdan avtomatik yozilgan, "
    "shuning uchun bosh harf, tinish belgilari va imlo xatolarini HISOBGA OLMA. "
    "Faqat grammatika xatolarini top: fel orni (weil -> fel oxirda, deshalb -> fel 2-ornda), "
    "artikel, Akkusativ/Dativ, fel tuslanishi, sozlar tartibi, predloglar.\n"
    "Savol: {q}\nMatn: {text}\n"
    'FAQAT JSON qaytar: {{"errors":[{{"wrong":"matndagi AYNAN shu qism (1-5 soz)",'
    '"right":"togri varianti","why":"1 gaplik ozbekcha sabab"}}],'
    '"comment":"1-2 gaplik ozbekcha rag\'batlantiruvchi xulosa"}}. Xato bolmasa errors bosh royxat.'
)


async def index(request):
    return web.FileResponse(os.path.join(HERE, "index.html"))


async def check(request):
    data = await request.json()
    text = str(data.get("text", ""))[:3000]
    q = str(data.get("q", ""))[:300]
    try:
        r = await claude.messages.create(
            model=MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": PROMPT.format(q=q, text=text)}],
        )
        raw = "".join(b.text for b in r.content if b.type == "text")
        m = re.search(r"\{.*\}", raw, re.S)
        return web.json_response(json.loads(m.group(0)))
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": str(e)}, status=500)


async def transcribe(request):
    if not os.environ.get("OPENAI_API_KEY"):
        return web.json_response({"error": "OPENAI_API_KEY yoq"}, status=501)
    from openai import AsyncOpenAI

    audio = await request.read()
    ctype = request.headers.get("Content-Type", "audio/webm")
    ext = "mp4" if "mp4" in ctype else "ogg" if "ogg" in ctype else "webm"
    try:
        tr = await AsyncOpenAI().audio.transcriptions.create(
            model="whisper-1", file=(f"voice.{ext}", audio), language="de"
        )
        return web.json_response({"text": tr.text})
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": str(e)}, status=500)


app = web.Application(client_max_size=20 * 1024 * 1024)
app.add_routes([
    web.get("/", index),
    web.post("/api/check", check),
    web.post("/api/transcribe", transcribe),
])

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
