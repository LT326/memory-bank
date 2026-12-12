"""memory_jobs（两套部分唯一索引 + heartbeat）

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-11

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        sa.text(
            """
            CREATE TABLE memory_jobs (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                task_type TEXT NOT NULL
                    CHECK (task_type IN ('turn', 'summarize', 'reflect')),
                session_id BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                turn_id BIGINT REFERENCES turns(id) ON DELETE CASCADE,
                stage TEXT
                    CHECK (stage IS NULL OR
                           stage IN ('embed', 'extract', 'resolve', 'fact_index')),
                range_start INTEGER,
                range_end INTEGER,
                trigger_turn_id BIGINT REFERENCES turns(id) ON DELETE SET NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                heartbeat_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT ck_memory_jobs_range CHECK (
                    range_start IS NULL OR (1 <= range_start AND range_start <= range_end)
                ),
                CONSTRAINT ck_memory_jobs_shape CHECK (
                    (task_type = 'turn' AND turn_id IS NOT NULL AND stage IS NOT NULL)
                    OR
                    (task_type <> 'turn' AND turn_id IS NULL AND stage IS NULL
                     AND range_start IS NOT NULL AND range_end IS NOT NULL)
                )
            )
            """
        )
    )
    # §5.6：两套键分开约束——并存会让同一条"第 41–44 轮摘要"写出两条记录
    op.execute(
        sa.text(
            "CREATE UNIQUE INDEX uq_memory_jobs_turn_stage ON memory_jobs (turn_id, stage) "
            "WHERE task_type = 'turn'"
        )
    )
    op.execute(
        sa.text(
            "CREATE UNIQUE INDEX uq_memory_jobs_range "
            "ON memory_jobs (task_type, session_id, range_start, range_end) "
            "WHERE task_type <> 'turn'"
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("DROP TABLE memory_jobs"))
