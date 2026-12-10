"""baseline

Revision ID: 0001
Revises:
Create Date: 2026-12-11 00:36:27.111373

"""

import sqlalchemy as sa

from alembic import op

# 模板保留 op / sa：autogenerate 产出的迁移体直接用它们。
# 空迁移里二者没有被引用，这里显式引用一次：既不触发 F401，
# 也不会在迁移真正用到它们时变成 RUF100（unused noqa）。
_ = (op, sa)

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
