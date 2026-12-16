import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, Header, HTTPException, Request
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    AsyncApiClient,
    AsyncMessagingApi,
    Configuration,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent

from app.config import settings
from app.memory import ConversationMemory
from app.ollama_client import OllamaClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_LINE_TEXT_LENGTH = 4900

memory = ConversationMemory(max_turns=settings.max_history_turns)
ollama = OllamaClient(
    base_url=settings.ollama_base_url,
    model=settings.ollama_model,
    system_prompt=settings.system_prompt,
    timeout=settings.ollama_timeout,
)
parser = WebhookParser(settings.line_channel_secret)


def split_text_for_line(text: str, limit: int = MAX_LINE_TEXT_LENGTH) -> List[str]:
    """將過長回覆分段（LINE 單則訊息上限 5000 字元，每次回覆最多 5 則）。"""
    if len(text) <= limit:
        return [text]
    chunks = [text[i : i + limit] for i in range(0, len(text), limit)]
    return chunks[:5]


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = Configuration(access_token=settings.line_channel_access_token)
    api_client = AsyncApiClient(config)
    app.state.line_api = AsyncMessagingApi(api_client)
    try:
        yield
    finally:
        await api_client.close()


app = FastAPI(title="LINE Ollama Bot", lifespan=lifespan)


@app.get("/health")
async def health():
    ollama_ok = await ollama.health_check()
    return {
        "status": "ok",
        "ollama_connected": ollama_ok,
        "model": settings.ollama_model,
    }


@app.post("/callback")
async def callback(
    request: Request,
    x_line_signature: str | None = Header(default=None),
):
    if not x_line_signature:
        raise HTTPException(status_code=400, detail="Missing X-Line-Signature header")

    body_bytes = await request.body()
    body = body_bytes.decode("utf-8")

    try:
        events = parser.parse(body, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature")

    line_api: AsyncMessagingApi = request.app.state.line_api

    for event in events:
        if not isinstance(event, MessageEvent):
            continue
        if not isinstance(event.message, TextMessageContent):
            continue

        user_id = getattr(event.source, "user_id", None) or "anonymous"
        user_text = event.message.text.strip()

        if user_text in {"/clear", "清除記憶", "重置對話"}:
            memory.clear(user_id)
            reply_texts = ["已清除您的對話記憶，我們可以開始新的話題！"]
        elif user_text in {"/help", "說明"}:
            reply_texts = [
                f"目前使用本地模型：{settings.ollama_model}\n"
                "指令說明：\n"
                "• /clear 或 清除記憶：重置上下文對話\n"
                "• /help 或 說明：顯示此幫助訊息"
            ]
        else:
            try:
                history = memory.get_history(user_id)
                ai_reply = await ollama.chat(user_text, history=history)
                memory.add_turn(user_id, user_text, ai_reply)
                reply_texts = split_text_for_line(ai_reply)
            except Exception as exc:
                logger.exception("Ollama request failed: %s", exc)
                reply_texts = [
                    "本地 AI 暫時無法回應，請確認 Ollama 服務是否已啟動且模型已下載。"
                ]

        messages = [TextMessage(text=t) for t in reply_texts]
        await line_api.reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=messages,
            )
        )

    return {"status": "ok"}
