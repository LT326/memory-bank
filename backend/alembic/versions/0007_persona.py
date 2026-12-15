"""persona 单行表（§C V23 / V58，T4.6）

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-15

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        sa.text(
            """
            CREATE TABLE persona (
                id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
                name TEXT NOT NULL,
                personality TEXT NOT NULL,
                style TEXT NOT NULL,
                relationship TEXT NOT NULL,
                deep_thinking BOOLEAN NOT NULL DEFAULT true,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            INSERT INTO persona (id, name, personality, style, relationship, deep_thinking)
            VALUES (1, '小忆', '温和、耐心、记性好', '口语化、简洁',
                    '长期陪伴的朋友', true)
            """
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("DROP TABLE persona"))
