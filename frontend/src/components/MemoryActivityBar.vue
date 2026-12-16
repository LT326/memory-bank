<script setup lang="ts">
import { computed } from "vue";

import { memoryState, retryFailedMemory } from "../state/memoryStore";
import { formatLocalDateTime } from "../utils/format";

const statusText = computed(() => {
  if (memoryState.eventsStatus === "connected") {
    return "实时连接";
  }
  if (memoryState.eventsStatus === "reconnecting") {
    return "重连中…";
  }
  return "连接中…";
});

const eventLine = computed(() => {
  const last = memoryState.lastMemoryEvent;
  if (!last) {
    return null;
  }
  const payload = last.payload;
  const summarySuffix =
    payload.summary_version !== null ? ` · 摘要 v${payload.summary_version}` : "";
  return `第 ${payload.turn_id} 轮记忆已更新：新增 ${payload.added} · 更新 ${payload.updated} · 撤回 ${payload.retracted}${summarySuffix}`;
});

const eventTime = computed(() => {
  const last = memoryState.lastMemoryEvent;
  return last ? formatLocalDateTime(last.receivedAt) : "";
});

function onRetry(): void {
  void retryFailedMemory();
}
</script>

<template>
  <div class="memory-activity-bar" data-testid="memory-activity-bar">
    <div class="activity-status-row">
      <span
        class="status-dot"
        :class="`status-dot-${memoryState.eventsStatus}`"
        aria-hidden="true"
      ></span>
      <span class="activity-status-text" data-testid="events-status">{{ statusText }}</span>
      <span v-if="eventTime" class="activity-event-time" data-testid="memory-event-time">
        {{ eventTime }}
      </span>
    </div>

    <div v-if="eventLine" class="activity-event-line" data-testid="memory-event-line">
      {{ eventLine }}
    </div>

    <div
      v-if="memoryState.retryMessage"
      class="activity-retry-message"
      data-testid="retry-message"
    >
      {{ memoryState.retryMessage }}
    </div>

    <div
      v-if="memoryState.memoryFailure"
      class="memory-failure-banner"
      data-testid="memory-failure-banner"
      role="alert"
    >
      <span class="failure-text">
        本轮记忆处理失败，可重试（第 {{ memoryState.memoryFailure.turnId }} 轮 ·
        {{ memoryState.memoryFailure.status }}）
      </span>
      <button
        type="button"
        class="ghost-button"
        data-testid="memory-retry-button"
        :disabled="memoryState.retryLoading"
        @click="onRetry"
      >
        {{ memoryState.retryLoading ? "重试中…" : "重试" }}
      </button>
    </div>

    <div v-if="memoryState.retryError" class="inline-error" data-testid="memory-retry-error">
      {{ memoryState.retryError }}
    </div>
  </div>
</template>
