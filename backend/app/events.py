"""进程内事件总线与 SSE 格式化（§6.1、§C V54/V55）。

- 单进程发布/订阅：每个订阅者一条有界 `asyncio.Queue`，`publish()` 同步扇出且永不抛异常；
- 慢订阅者队列满时丢最旧一条并记 warning，避免拖慢流水线；
- `format_sse()` 输出 `event: <name>\ndata: <json>\n\n`；无历史回放（前端重连自行拉全量）。
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

MAX_SUBSCRIBER_QUEUE = 256


class EventBus:
    """最小进程内广播总线：只服务同一事件循环内的 SSE 订阅者。"""

    def __init__(self, max_queue_size: int = MAX_SUBSCRIBER_QUEUE) -> None:
        self._max_queue_size = max_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=self._max_queue_size
        )
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, event: str, payload: dict[str, Any]) -> None:
        """扇出到所有订阅者；任何异常只记日志，绝不打断调用方业务。"""
        message = {"event": event, "payload": payload}
        try:
            subscribers = list(self._subscribers)
        except Exception as exc:  # noqa: BLE001 - 发布永不影响业务
            logger.warning("事件总线读取订阅者失败：%s", type(exc).__name__)
            return
        for queue in subscribers:
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                logger.warning("events 慢订阅者队列已满，丢弃最旧事件")
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    queue.put_nowait(message)
                except asyncio.QueueFull:
                    pass
            except Exception as exc:  # noqa: BLE001 - 单个订阅者异常不拖累其它
                logger.warning("events 发布到订阅者失败：%s", type(exc).__name__)


def format_sse(event: str, payload: dict[str, Any]) -> str:
    """把事件与 payload 编成一帧 SSE（UTF-8、中文不转义）。"""
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


bus = EventBus()


def subscribe() -> asyncio.Queue[dict[str, Any]]:
    return bus.subscribe()


def unsubscribe(queue: asyncio.Queue[dict[str, Any]]) -> None:
    bus.unsubscribe(queue)


def publish(event: str, payload: dict[str, Any]) -> None:
    bus.publish(event, payload)
