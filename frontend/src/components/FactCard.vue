<script setup lang="ts">
import { ref, watch } from "vue";

import type { FactItem } from "../api/types";
import { formatLocalDateTime, statusLabel } from "../utils/format";

const props = defineProps<{
  fact: FactItem;
  deleting: boolean;
}>();

const emit = defineEmits<{ (event: "confirm-delete"): void }>();

const expanded = ref(props.fact.status === "active");
const confirming = ref(false);

watch(
  () => props.fact.status,
  (status) => {
    expanded.value = status === "active";
    if (status !== "active") {
      confirming.value = false;
    }
  },
);

function onConfirm(): void {
  if (props.deleting) {
    return;
  }
  emit("confirm-delete");
}

function statusClass(status: string): string {
  if (status === "active" || status === "superseded" || status === "retracted") {
    return `status-${status}`;
  }
  return "status-unknown";
}
</script>

<template>
  <article
    class="fact-card"
    :class="{ 'fact-card-inactive': props.fact.status !== 'active' }"
    data-testid="fact-card"
    :data-fact-id="props.fact.id"
    :data-status="props.fact.status"
  >
    <div class="fact-card-header">
      <button
        type="button"
        class="fact-title-button"
        data-testid="fact-toggle"
        :aria-expanded="expanded"
        @click="expanded = !expanded"
      >
        <span class="fact-text" data-testid="fact-text">{{ props.fact.text }}</span>
        <span class="status-badge" :class="statusClass(props.fact.status)" data-testid="fact-status">
          {{ statusLabel(props.fact.status) }}
        </span>
      </button>
    </div>

    <div v-if="expanded" class="fact-details" data-testid="fact-details">
      <dl class="fact-fields">
        <div class="fact-field">
          <dt>subject</dt>
          <dd data-field="subject">{{ props.fact.subject }}</dd>
        </div>
        <div class="fact-field">
          <dt>predicate</dt>
          <dd data-field="predicate">{{ props.fact.predicate }}</dd>
        </div>
        <div class="fact-field">
          <dt>object</dt>
          <dd data-field="object">{{ props.fact.object }}</dd>
        </div>
        <div class="fact-field">
          <dt>id</dt>
          <dd data-field="id">{{ props.fact.id }}</dd>
        </div>
        <div class="fact-field">
          <dt>confirm_count</dt>
          <dd data-field="confirm_count">{{ props.fact.confirm_count }}</dd>
        </div>
        <div class="fact-field">
          <dt>recall_count</dt>
          <dd data-field="recall_count">{{ props.fact.recall_count }}</dd>
        </div>
        <div class="fact-field">
          <dt>supersedes_id</dt>
          <dd data-field="supersedes_id">{{ props.fact.supersedes_id ?? "—" }}</dd>
        </div>
        <div class="fact-field">
          <dt>evidence_turn_id</dt>
          <dd data-field="evidence_turn_id">{{ props.fact.evidence_turn_id }}</dd>
        </div>
        <div class="fact-field fact-field-quote">
          <dt>evidence_quote</dt>
          <dd data-field="evidence_quote" class="evidence-quote">
            {{ props.fact.evidence_quote }}
          </dd>
        </div>
        <div class="fact-field">
          <dt>last_confirmed_at</dt>
          <dd data-field="last_confirmed_at">
            {{ formatLocalDateTime(props.fact.last_confirmed_at) }}
          </dd>
        </div>
        <div class="fact-field">
          <dt>last_recalled_at</dt>
          <dd data-field="last_recalled_at">
            {{ formatLocalDateTime(props.fact.last_recalled_at) }}
          </dd>
        </div>
        <div class="fact-field">
          <dt>created_at</dt>
          <dd data-field="created_at">{{ formatLocalDateTime(props.fact.created_at) }}</dd>
        </div>
        <div class="fact-field">
          <dt>updated_at</dt>
          <dd data-field="updated_at">{{ formatLocalDateTime(props.fact.updated_at) }}</dd>
        </div>
        <div class="fact-field">
          <dt>retracted_at</dt>
          <dd data-field="retracted_at">{{ formatLocalDateTime(props.fact.retracted_at) }}</dd>
        </div>
      </dl>
    </div>

    <div v-if="props.fact.status === 'active'" class="fact-actions">
      <template v-if="!confirming">
        <button
          type="button"
          class="danger-button"
          data-testid="delete-button"
          :disabled="props.deleting"
          @click="confirming = true"
        >
          撤回（软删除）
        </button>
      </template>
      <template v-else>
        <span class="confirm-hint">确认撤回这条事实？</span>
        <button
          type="button"
          class="danger-button"
          data-testid="confirm-delete"
          :disabled="props.deleting"
          @click="onConfirm"
        >
          {{ props.deleting ? "撤回中…" : "确认撤回" }}
        </button>
        <button
          type="button"
          class="ghost-button"
          data-testid="cancel-delete"
          :disabled="props.deleting"
          @click="confirming = false"
        >
          取消
        </button>
      </template>
    </div>
  </article>
</template>
