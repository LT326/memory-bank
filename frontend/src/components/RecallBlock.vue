<script setup lang="ts">
import { ref } from "vue";

import type { RecallEventPayload, RecallItem } from "../api/types";
import { formatScore, formatTimeRange } from "../utils/format";

const props = defineProps<{ recall: RecallEventPayload }>();
const open = ref(false);

function kindLabel(kind: string): string {
  if (kind === "chunk") {
    return "chunk 情景";
  }
  if (kind === "fact") {
    return "fact 档案";
  }
  return kind;
}

function scoreLine(item: RecallItem): string {
  return [
    `dense=${formatScore(item.dense_cosine, 4)}`,
    `bm25=${formatScore(item.bm25, 4)}`,
    `bm25_raw=${formatScore(item.bm25_raw, 4)}`,
    `rrf=${formatScore(item.rrf, 6)}`,
    `final=${formatScore(item.final, 6)}`,
  ].join(" ");
}
</script>

<template>
  <div class="recall-block" data-testid="recall-block">
    <button
      type="button"
      class="collapse-header"
      data-testid="recall-header"
      :aria-expanded="open"
      @click="open = !open"
    >
      本轮召回明细（{{ props.recall.items.length }} 条）
    </button>
    <div v-if="open" class="recall-body" data-testid="recall-body">
      <div class="recall-meta">
        <div>
          检索式：{{ props.recall.queries.length ? props.recall.queries.join(" / ") : "—" }}
        </div>
        <div>时间窗：{{ formatTimeRange(props.recall.time_range) }}</div>
      </div>
      <div v-if="props.recall.items.length === 0" class="placeholder">本轮没有召回候选</div>
      <template v-else>
        <div
          v-for="item in props.recall.items"
          :key="`${item.kind}-${item.pk}`"
          class="recall-item"
          data-testid="recall-item"
        >
          <div class="recall-item-head">
            <span class="kind-badge">{{ kindLabel(item.kind) }}</span>
            <span class="recall-turn">turn #{{ item.turn_id }}</span>
            <span v-if="item.in_time_range" class="tag">时间窗内</span>
            <span v-if="!item.kept_by_floor" class="tag tag-warn">未过门槛</span>
          </div>
          <div class="recall-scores" data-testid="recall-scores">{{ scoreLine(item) }}</div>
          <div class="recall-text">{{ item.text }}</div>
          <div v-if="item.annotation" class="recall-annotation" data-testid="recall-annotation">
            {{ item.annotation }}
          </div>
        </div>
      </template>
    </div>
  </div>
</template>
