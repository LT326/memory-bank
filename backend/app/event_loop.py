"""事件循环策略（方案 §5.6、docs/开发文档.md §C V21）。

psycopg3 异步不支持 Windows 默认的 ProactorEventLoop，连接会直接报错，
必须改用 SelectorEventLoop。
"""

from __future__ import annotations

import asyncio


def use_selector_event_loop() -> None:
    """在创建事件循环之前调用（脚本入口、uvicorn 启动前）。

    `WindowsSelectorEventLoopPolicy` 只在 Windows 上存在；其它平台默认就是
    selector 循环，取不到就什么都不做。
    """
    policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy is not None:
        asyncio.set_event_loop_policy(policy())


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """uvicorn 自定义 loop 入口：`uvicorn.run(..., loop="app.event_loop:selector_loop_factory")`。

    uvicorn 0.56 的 asyncio loop factory 在 Windows 上无视 policy 直接返回
    ProactorEventLoop；经自定义 `loop` 入口传本函数（uvicorn 把它直接交给
    asyncio Runner 的 `loop_factory`，要求无参调用返回循环实例），确保 lifespan 与
    psycopg3 异步共用 SelectorEventLoop（§C V21）。
    """
    return asyncio.SelectorEventLoop()
