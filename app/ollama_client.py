from datetime import datetime, timedelta
import json
from typing import Any, Dict, List, Optional
import httpx
import zhconv


class OllamaClient:
    """非同步 Ollama /api/chat 客戶端。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        system_prompt: str,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.system_prompt = system_prompt
        self.timeout = timeout

    async def chat(
        self,
        user_message: str,
        history: List[dict[str, str]] | None = None,
    ) -> str:
        messages: List[dict[str, str]] = []
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")
        time_context = f"現在的本地時間是：{now_str}。若使用者詢問現在時間、日期或星期，請直接以此為準回答。"
        sys_prompt = (
            f"{self.system_prompt}\n{time_context}"
            if self.system_prompt
            else time_context
        )
        messages.append({"role": "system", "content": sys_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        content = data.get("message", {}).get("content", "").strip()
        if not content:
            return "（模型沒有產生回覆內容）"
        return zhconv.convert(content, "zh-tw")

    async def parse_reminder(
        self,
        user_message: str,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """使用 Ollama JSON 模式解析自然語言定時提醒，若非提醒請求則回傳 None。"""
        current = now or datetime.now()
        prompt = (
            f"現在時間是：{current.strftime('%Y-%m-%d %H:%M:%S')}。\n"
            "請判斷使用者的訊息是否為「設定定時提醒／鬧鐘」的請求，並只回傳 JSON 格式。\n"
            "JSON 欄位規定：\n"
            '- "is_reminder": boolean（是否要設定提醒）\n'
            '- "delay_seconds": integer 或 null（若是相對時間如「5分鐘後」「1小時後」「30秒後」，請換算成秒數；否則填 null）\n'
            '- "remind_at": string 或 null（若是指定時間如「明天早上9點」「今天20:30」「每天早上8點」，請填 ISO 格式 "YYYY-MM-DDTHH:MM:SS"；若已用 delay_seconds 則填 null）\n'
            '- "repeat": "none" | "daily" | "weekly"（沒有重複填 "none"，每天填 "daily"，每週填 "weekly"）\n'
            '- "content": string（要提醒的事項內容，簡短明確）\n\n'
            f"使用者訊息：{user_message}"
        )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        raw_content = data.get("message", {}).get("content", "").strip()
        if not raw_content:
            return None

        parsed = json.loads(raw_content)
        if not parsed.get("is_reminder"):
            return None

        remind_dt: Optional[datetime] = None
        delay = parsed.get("delay_seconds")
        if isinstance(delay, (int, float)) and delay > 0:
            remind_dt = current + timedelta(seconds=int(delay))
        elif parsed.get("remind_at"):
            remind_dt = datetime.fromisoformat(str(parsed["remind_at"]))
            if remind_dt <= current:
                remind_dt += timedelta(days=1)

        if remind_dt is None:
            return None

        repeat = parsed.get("repeat", "none")
        if repeat not in {"none", "daily", "weekly"}:
            repeat = "none"

        content = str(parsed.get("content") or "時間到了").strip()
        return {
            "remind_at": remind_dt,
            "repeat": repeat,
            "content": content,
        }

    async def analyze_stock(
        self,
        metrics_text: str,
        user_question: str = "",
    ) -> str:
        """根據客觀技術指標數據，請本地 AI 進行簡潔的多空趨勢與風險判讀。"""
        question_line = (
            f"\n使用者特別想問：{user_question}，請直接根據下方技術數據的均線與近20日高低點回答客觀觀察區間，不要拒絕回答。\n"
            if user_question
            else ""
        )
        prompt = (
            "你是一位客觀謹慎的股市技術分析助理，請只針對下方【即時數據】中的這檔標的做分析（嚴禁捏造或補充其他股票代號與公司）：\n"
            "輸出格式規定（非常重要）：\n"
            "- 純文字輸出，嚴禁使用任何 Markdown 符號（如 **、###、*、\\）。\n"
            "- 簡潔俐落，不要使用多餘的標點符號，控制在 120～180 字內。\n"
            "內容包含：\n"
            "1. 趨勢位置：股價與 MA5/MA20/MA60 的位置關係\n"
            "2. 動能與量能：RSI(14)、MACD 與量能狀態\n"
            "3. 觀察區間與風險：月線/季線與近20日高低點支撐壓力，附註僅供參考非投資建議\n"
            f"{question_line}\n"
            f"【即時數據】\n{metrics_text}"
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        content = data.get("message", {}).get("content", "").strip()
        if not content:
            return "（模型未產生分析內容）"
        # 移除模型偶爾輸出的多餘 Markdown 符號，讓 LINE 畫面乾淨
        for token in ("**", "###", "##", "\\"):
            content = content.replace(token, "")
        return zhconv.convert(content.strip(), "zh-tw")

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except httpx.HTTPError:
            return False
