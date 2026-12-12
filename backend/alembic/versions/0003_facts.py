"""facts + active 部分唯一索引

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        sa.text(
            """
            CREATE TABLE facts (
                id BIGINT NOT NULL DEFAULT nextval('mb_entity_id') PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (status IN ('active', 'superseded', 'retracted')),
                retracted_at TIMESTAMPTZ,
                supersedes_id BIGINT REFERENCES facts(id),
                evidence_turn_id BIGINT NOT NULL REFERENCES turns(id),
                evidence_quote TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                last_confirmed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                confirm_count INTEGER NOT NULL DEFAULT 0,
                last_recalled_at TIMESTAMPTZ,
                recall_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
    )
    # §5.2：(subject, predicate, object) 在 status='active' 内唯一
    op.execute(
        sa.text(
            "CREATE UNIQUE INDEX uq_facts_active ON facts (subject, predicate, object) "
            "WHERE status = 'active'"
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("DROP TABLE facts"))
