"""sessions / turns / messages / chunks

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # V26：chunks.id 与 facts.id 共用同一序列，映射到 Milvus pk 时跨 kind 全局唯一
    op.execute(sa.text("CREATE SEQUENCE mb_entity_id AS BIGINT"))

    op.execute(
        sa.text(
            """
            CREATE TABLE sessions (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                title TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE turns (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                session_id BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                turn_index INTEGER NOT NULL CHECK (turn_index >= 1),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT uq_turns_session_turn_index UNIQUE (session_id, turn_index)
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE messages (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                turn_id BIGINT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                reasoning_content TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    )
    op.execute(sa.text("CREATE INDEX ix_messages_turn_id ON messages (turn_id)"))
    op.execute(
        sa.text(
            """
            CREATE TABLE chunks (
                id BIGINT NOT NULL DEFAULT nextval('mb_entity_id') PRIMARY KEY,
                turn_id BIGINT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                session_id BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                text TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT uq_chunks_turn_seq UNIQUE (turn_id, seq)
            )
            """
        )
    )
    op.execute(sa.text("CREATE INDEX ix_chunks_turn_id ON chunks (turn_id)"))


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("DROP TABLE chunks"))
    op.execute(sa.text("DROP TABLE messages"))
    op.execute(sa.text("DROP TABLE turns"))
    op.execute(sa.text("DROP TABLE sessions"))
    op.execute(sa.text("DROP SEQUENCE mb_entity_id"))
