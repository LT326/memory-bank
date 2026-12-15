"""memory_jobs status 取值约束（§C V28）

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-15

"""

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0006"
down_revision: str | None = "0005"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        sa.text(
            "ALTER TABLE memory_jobs ADD CONSTRAINT ck_memory_jobs_status "
            "CHECK (status IN ('pending', 'running', 'done', 'failed', 'partial'))"
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(sa.text("ALTER TABLE memory_jobs DROP CONSTRAINT ck_memory_jobs_status"))
