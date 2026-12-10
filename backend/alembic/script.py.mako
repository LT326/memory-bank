"""${message}

Revision ID: ${up_revision}
% if down_revision:
Revises: ${down_revision | comma,n}
% else:
Revises:
% endif
Create Date: ${create_date}

"""

import sqlalchemy as sa

from alembic import op
${(imports + "\n") if imports else ""}
# 模板保留 op / sa：autogenerate 产出的迁移体直接用它们。
# 空迁移里二者没有被引用，这里显式引用一次：既不触发 F401，
# 也不会在迁移真正用到它们时变成 RUF100（unused noqa）。
_ = (op, sa)

# revision identifiers, used by Alembic.
revision: str = ${repr(up_revision).replace("'", '"')}
down_revision: str | None = ${repr(down_revision).replace("'", '"')}
branch_labels: str | None = ${repr(branch_labels).replace("'", '"')}
depends_on: str | None = ${repr(depends_on).replace("'", '"')}


def upgrade() -> None:
    """Upgrade schema."""
% if upgrades:
    ${upgrades}
% endif


def downgrade() -> None:
    """Downgrade schema."""
% if downgrades:
    ${downgrades}
% endif
