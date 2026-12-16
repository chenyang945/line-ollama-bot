# 本地 AI（Ollama）串聯 LINE Bot

使用 **FastAPI**、**LINE Bot SDK v3** 與 **Ollama** 建立的本地 AI LINE 聊天機器人，支援：
- 依使用者保留多輪對話記憶（滑動視窗）
- 自訂系統提示詞（System Prompt / 角色設定）
- `/clear`（或 `清除記憶`）重置對話上下文
- 長回覆自動分段傳送

---

## 1. 準備本地 AI（Ollama）

1. 安裝 [Ollama](https://ollama.com/)
2. 下載並測試模型（例如 `llama3.2` 或 `qwen2.5:7b`）：
   ```bash
   ollama pull llama3.2
   ollama serve
   ```
   > 預設會在 `http://localhost:11434` 提供 API 服務。

---

## 2. 建立 LINE Messaging API Channel

1. 前往 [LINE Developers Console](https://developers.line.biz/console/) 登入並建立 Provider 與 **Messaging API** Channel。
2. 在 **Basic settings** 頁面取得 **Channel secret**。
3. 在 **Messaging API** 頁面：
   - 發行並複製 **Channel access token (long-lived)**。
   - **Auto-reply messages**（自動回覆訊息）建議設為 **Disabled**，避免與機器人回覆衝突。
   - 稍後取得公開 HTTPS 網址後，將 **Webhook URL** 設為 `https://<你的網域>/callback` 並開啟 **Use webhook**。

---

## 3. 安裝與啟動本專案

```bash
cd line-ollama-bot
cp .env.example .env
```

編輯 `.env`，填入剛剛取得的 LINE 金鑰與欲使用的 Ollama 模型：

```env
LINE_CHANNEL_SECRET=你的_Channel_Secret
LINE_CHANNEL_ACCESS_TOKEN=你的_Channel_Access_Token
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
SYSTEM_PROMPT=你是一個親切且專業的繁體中文 AI 助理，請用簡潔清楚的方式回答問題。
MAX_HISTORY_TURNS=10
```

建立虛擬環境並啟動伺服器：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

確認健康檢查端點：
```bash
curl http://localhost:8000/health
```

---

## 4. 透過 HTTPS Tunnel 對外公開 Webhook

LINE Webhook 需要公開的 HTTPS 網址，本機開發可使用 **Cloudflare Tunnel** 或 **ngrok**：

- **方式 A：Cloudflare Tunnel（免註冊快速測試）**
  ```bash
  cloudflared tunnel --url http://localhost:8000
  ```
- **方式 B：ngrok**
  ```bash
  ngrok http 8000
  ```

將產生的 `https://xxxx...` 網址加上 `/callback`（例如 `https://xxxx.trycloudflare.com/callback`），貼回 LINE Developers Console 的 **Webhook URL** 並點擊 **Verify**，顯示 Success 即完成串聯！

---

## 5. 執行單元測試

```bash
.venv/bin/pytest -v
```
