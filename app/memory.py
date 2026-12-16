from collections import defaultdict, deque
from typing import Deque, Dict, List


class ConversationMemory:
    """依使用者 ID 管理對話歷史紀錄（滑動視窗）。"""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        # 每一輪包含 user 與 assistant 兩則訊息
        self._store: Dict[str, Deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=max_turns * 2)
        )

    def get_history(self, user_id: str) -> List[dict[str, str]]:
        return list(self._store[user_id])

    def add_turn(self, user_id: str, user_message: str, assistant_message: str) -> None:
        history = self._store[user_id]
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_message})

    def clear(self, user_id: str) -> None:
        self._store.pop(user_id, None)
