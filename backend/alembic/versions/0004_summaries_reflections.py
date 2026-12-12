"""summaries / reflections（covered range + stale）

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-11

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # V24：range 坐标系 = 会话内 turn_index（从 1 起），闭区间，start = end 表示单轮
    op.execute(
        sa.text(
            """
            CREATE TABLE summaries (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                session_id BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                range_start INTEGER NOT NULL,
                range_end INTEGER NOT NULL,
                topic TEXT NOT NULL,
                open_items TEXT NOT NULL,
                tone TEXT NOT NULL,
                stale BOOLEAN NOT NULL DEFAULT false,
                stale_reason BIGINT REFERENCES facts(id),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT ck_summaries_range
                    CHECK (1 <= range_start AND range_start <= range_end),
                CONSTRAINT uq_summaries_session_version UNIQUE (session_id, version)
            )
            """
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX ix_summaries_session_range "
            "ON summaries (session_id, range_start, range_end)"
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE reflections (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                session_id BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                range_start INTEGER NOT NULL,
                range_end INTEGER NOT NULL,
                content TEXT NOT NULL,
                stale BOOLEAN NOT NULL DEFAULT false,
                stale_reason BIGINT REFERENCES facts(id),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT ck_reflections_range
                    CHECK (1 <= range_start AND range_start <= range_end),
                CONSTRAINT uq_reflections_session_version UNIQUE (session_id, version)
            )
            """
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX ix_reflections_session_range "
            "ON reflections (session_id, range_start, range_end)"
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("DROP TABLE reflections"))
    op.execute(sa.text("DROP TABLE summaries"))
