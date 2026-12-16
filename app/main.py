import asyncio
import logging
import re
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, Header, HTTPException, Request
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    PushMessageRequest,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent

from app.config import settings
from app.memory import ConversationMemory
from app.ollama_client import OllamaClient
from app.reminders import ReminderStore
from app.stock_analyzer import fetch_stock_summary, format_stock_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_LINE_TEXT_LENGTH = 4900
REMINDER_KEYWORDS = ("提醒", "鬧鐘", "定時", "通知我", "叫我", "remind")
REPEAT_LABELS = {"none": "單次", "daily": "每天", "weekly": "每週"}
STOCK_CMD_PATTERN = re.compile(
    r"^(?:/stock|分析|股市|查股價|幫我分析)\s*([0-9]{4,6}[A-Za-z]?|[A-Za-z]{1,6}(?:\.[A-Za-z]{1,4})?)(?:\s*(.*))?$",
    re.IGNORECASE,
)

memory = ConversationMemory(max_turns=settings.max_history_turns)
ollama = OllamaClient(
    base_url=settings.ollama_base_url,
    model=settings.ollama_model,
    system_prompt=settings.system_prompt,
    timeout=settings.ollama_timeout,
)
reminders = ReminderStore("reminders.db")
parser = WebhookParser(settings.line_channel_secret)


def split_text_for_line(text: str, limit: int = MAX_LINE_TEXT_LENGTH) -> List[str]:
    """將過長回覆分段（LINE 單則訊息上限 5000 字元，每次回覆最多 5 則）。"""
    if len(text) <= limit:
        return [text]
    chunks = [text[i : i + limit] for i in range(0, len(text), limit)]
    return chunks[:5]


def looks_like_reminder_request(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in REMINDER_KEYWORDS)


async def reminder_scheduler_loop(line_api: MessagingApi) -> None:
    """背景每 10 秒檢查一次到期提醒，並透過 LINE Push API 主動推播。"""
    while True:
        try:
            due_list = reminders.pop_due_reminders()
            for item in due_list:
                if item.user_id == "anonymous":
                    continue
                repeat_note = (
                    f"（{REPEAT_LABELS[item.repeat]}提醒）"
                    if item.repeat != "none"
                    else ""
                )
                msg = f"⏰ 定時提醒{repeat_note}：\n{item.content}"
                try:
                    await asyncio.to_thread(
                        line_api.push_message,
                        PushMessageRequest(
                            to=item.user_id,
                            messages=[TextMessage(text=msg)],
                        ),
                    )
                except Exception as exc:
                    logger.exception("Failed to push reminder %s: %s", item.id, exc)
        except Exception as exc:
            logger.exception("Reminder scheduler error: %s", exc)
        await asyncio.sleep(10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = Configuration(access_token=settings.line_channel_access_token)
    with ApiClient(config) as api_client:
        line_api = MessagingApi(api_client)
        app.state.line_api = line_api
        scheduler_task = asyncio.create_task(reminder_scheduler_loop(line_api))
        try:
            yield
        finally:
            scheduler_task.cancel()
            try:
                await scheduler_task
            except asyncio.CancelledError:
                pass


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

    line_api: MessagingApi = request.app.state.line_api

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
                "指令與功能說明：\n"
                "• 分析 2330 或 /stock NVDA：抓取即時股價與技術指標並由 AI 判讀\n"
                "• 直接說「5分鐘後提醒我喝水」或「每天早上8點提醒我吃藥」即可設定提醒\n"
                "• /reminders 或 提醒列表：查看目前排程中的提醒\n"
                "• /cancel 編號 或 取消提醒 編號：取消指定提醒\n"
                "• /clear 或 清除記憶：重置上下文對話\n"
                "• /help 或 說明：顯示此幫助訊息"
            ]
        elif (stock_match := STOCK_CMD_PATTERN.match(user_text)) is not None:
            raw_symbol = stock_match.group(1).strip()
            extra_question = (stock_match.group(2) or "").strip()
            try:
                summary = await asyncio.to_thread(fetch_stock_summary, raw_symbol)
                metrics_text = format_stock_metrics(summary)
                try:
                    ai_analysis = await ollama.analyze_stock(
                        metrics_text, user_question=extra_question
                    )
                    combined = f"📊 股市即時數據：\n{metrics_text}\n\n🤖 AI 趨勢判讀：\n{ai_analysis}"
                except Exception as exc:
                    logger.warning("Ollama stock analysis failed: %s", exc)
                    combined = f"📊 股市即時數據：\n{metrics_text}\n\n（本地 AI 暫時無法產生文字判讀）"
                memory.add_turn(user_id, user_text, combined)
                reply_texts = split_text_for_line(combined)
            except ValueError as exc:
                reply_texts = [str(exc)]
            except Exception as exc:
                logger.exception("Stock fetch failed: %s", exc)
                reply_texts = ["查詢股市資料時發生錯誤，請稍後再試。"]
        elif user_text in {"/reminders", "提醒列表", "查看提醒"}:
            items = reminders.list_by_user(user_id)
            if not items:
                reply_texts = ["您目前沒有排程中的提醒。"]
            else:
                lines = ["📋 目前排程中的提醒："]
                for it in items:
                    time_str = it.remind_at.strftime("%Y-%m-%d %H:%M")
                    rep = REPEAT_LABELS.get(it.repeat, "單次")
                    lines.append(f"#{it.id} [{time_str} / {rep}] {it.content}")
                lines.append("\n輸入「取消提醒 編號」可刪除提醒。")
                reply_texts = ["\n".join(lines)]
        elif user_text.startswith(("/cancel ", "取消提醒 ")):
            raw_id = user_text.split(maxsplit=1)[1].lstrip("#").strip()
            if raw_id.isdigit() and reminders.cancel(user_id, int(raw_id)):
                reply_texts = [f"已取消提醒 #{raw_id}。"]
            else:
                reply_texts = [f"找不到編號為 #{raw_id} 的進行中提醒。"]
        else:
            parsed_reminder = None
            if looks_like_reminder_request(user_text):
                try:
                    parsed_reminder = await ollama.parse_reminder(user_text)
                except Exception as exc:
                    logger.warning("Reminder parse failed, falling back to chat: %s", exc)

            if parsed_reminder:
                r_id = reminders.add(
                    user_id=user_id,
                    content=parsed_reminder["content"],
                    remind_at=parsed_reminder["remind_at"],
                    repeat=parsed_reminder["repeat"],
                )
                time_str = parsed_reminder["remind_at"].strftime("%Y-%m-%d %H:%M:%S")
                rep = REPEAT_LABELS.get(parsed_reminder["repeat"], "單次")
                reply_texts = [
                    f"✅ 已為您設定提醒 #{r_id}：\n"
                    f"時間：{time_str}（{rep}）\n"
                    f"內容：{parsed_reminder['content']}"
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
        await asyncio.to_thread(
            line_api.reply_message,
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=messages,
            ),
        )

    return {"status": "ok"}
