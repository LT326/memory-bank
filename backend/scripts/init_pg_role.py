"""创建应用角色 `mb_app`（一次性幂等脚本，**不进 Alembic**）。

方案 §11 风险 11 / docs/开发文档.md §C V16：应用账号不得是 superuser。
以 `memory_bank`（compose 的 `POSTGRES_USER`，集群唯一 superuser）连接执行；
口令取 `.env` 的 `POSTGRES_PASSWORD`，host / port / dbname 解析自 `DATABASE_URL`。

幂等覆盖三种重跑：角色已存在、授权已存在、`alembic_version` 属主已是 `mb_app`（或表不存在）。
"""

from __future__ import annotations

import asyncio
import sys
from urllib.parse import urlsplit

from psycopg import AsyncConnection, sql

from app.config import ENV_FILE
from app.event_loop import use_selector_event_loop

ADMIN_ROLE = "memory_bank"
APP_ROLE = "mb_app"


def _read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _admin_conninfo(env: dict[str, str]) -> dict[str, object]:
    parts = urlsplit(env["DATABASE_URL"])
    return {
        "host": parts.hostname,
        "port": parts.port or 5432,
        "dbname": parts.path.lstrip("/"),
        "user": ADMIN_ROLE,
        "password": env["POSTGRES_PASSWORD"],
    }


async def main() -> int:
    env = _read_env()
    app_password = env["MB_APP_PASSWORD"]

    conn = await AsyncConnection.connect(**_admin_conninfo(env), autocommit=True)  # type: ignore[arg-type]
    async with conn, conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,))
            role_exists = await cur.fetchone() is not None

            role_sql = sql.SQL(
                "{} {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE"
            )
            if role_exists:
                await cur.execute(
                    role_sql.format(
                        sql.SQL("ALTER ROLE"), sql.Identifier(APP_ROLE), sql.Literal(app_password)
                    )
                )
                role_action = "ALTER ROLE（角色已存在，同步口令与属性）"
            else:
                await cur.execute(
                    role_sql.format(
                        sql.SQL("CREATE ROLE"), sql.Identifier(APP_ROLE), sql.Literal(app_password)
                    )
                )
                role_action = "CREATE ROLE"

            await cur.execute(
                sql.SQL("GRANT CREATE ON SCHEMA public TO {}").format(sql.Identifier(APP_ROLE))
            )

            await cur.execute(
                "SELECT tableowner FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename = 'alembic_version'"
            )
            row = await cur.fetchone()
            if row is None:
                owner_action = "跳过（alembic_version 不存在，全新库尚未迁移）"
            elif row[0] == APP_ROLE:
                owner_action = "跳过（属主已是 mb_app）"
            else:
                await cur.execute(
                    sql.SQL("ALTER TABLE alembic_version OWNER TO {}").format(
                        sql.Identifier(APP_ROLE)
                    )
                )
                owner_action = f"ALTER TABLE alembic_version OWNER TO {APP_ROLE}（原属主 {row[0]}）"

            await cur.execute(
                "SELECT rolsuper, rolcreatedb, rolcreaterole FROM pg_roles WHERE rolname = %s",
                (APP_ROLE,),
            )
            flags = await cur.fetchone()
            await cur.execute(
                "SELECT has_schema_privilege(%s, 'public', 'CREATE')", (APP_ROLE,)
            )
            can_create = (await cur.fetchone())[0]

    print(f"role   : {role_action}")
    print("grant  : GRANT CREATE ON SCHEMA public（天然幂等）")
    print(f"owner  : {owner_action}")
    print(
        f"verify : rolsuper={flags[0]} rolcreatedb={flags[1]} rolcreaterole={flags[2]} "
        f"create_on_public={can_create}"
    )
    return 0


if __name__ == "__main__":
    use_selector_event_loop()
    sys.exit(asyncio.run(main()))
