<script setup lang="ts">
import { computed, ref } from "vue";

import type { SearchItem } from "../api/types";
import { formatLocalDateTime, recallScores } from "../utils/format";

const TEXT_PREVIEW_LENGTH = 160;

const props = defineProps<{ item: SearchItem }>();
const textExpanded = ref(false);

const scores = computed(() => recallScores(props.item));
const textChars = computed(() => Array.from(props.item.text));
const isLongText = computed(() => textChars.value.length > TEXT_PREVIEW_LENGTH);
const displayText = computed(() => {
  if (!isLongText.value || textExpanded.value) {
    return props.item.text;
  }
  return `${textChars.value.slice(0, TEXT_PREVIEW_LENGTH).join("")}…`;
});

function kindLabel(kind: string): string {
  if (kind === "chunk") {
    return "chunk 情景片段";
  }
  if (kind === "fact") {
    return "fact 档案事实";
  }
  return kind;
}
</script>

<template>
  <article
    class="recall-card"
    :class="{
      'recall-card-rejected': !props.item.kept_by_floor,
      'recall-card-selected': props.item.selected,
    }"
    data-testid="search-recall-card"
    :data-kind="props.item.kind"
    :data-selected="String(props.item.selected)"
    :data-kept-by-floor="String(props.item.kept_by_floor)"
  >
    <div class="recall-card-head">
      <span class="kind-badge">{{ kindLabel(props.item.kind) }}</span>
      <span class="recall-card-id" data-testid="recall-card-meta">
        turn #{{ props.item.turn_id }} · session #{{ props.item.session_id }} ·
        {{ formatLocalDateTime(props.item.created_at) }}
      </span>
    </div>

    <div class="recall-card-tags">
      <span v-if="props.item.in_time_range" class="tag">时间窗内</span>
      <span v-if="!props.item.kept_by_floor" class="tag tag-warn">未过门槛</span>
      <span v-if="props.item.selected" class="tag tag-selected">top-k 入选</span>
    </div>

    <div class="recall-card-text" data-testid="recall-card-text">{{ displayText }}</div>
    <button
      v-if="isLongText"
      type="button"
      class="link-button"
      data-testid="recall-text-toggle"
      @click="textExpanded = !textExpanded"
    >
      {{ textExpanded ? "收起" : "展开全文" }}
    </button>

    <dl class="recall-score-grid" data-testid="recall-score-grid">
      <div v-for="score in scores" :key="score.label" class="recall-score-item">
        <dt>{{ score.label }}</dt>
        <dd :data-score="score.label">{{ score.value }}</dd>
      </div>
    </dl>

    <div class="recall-card-extra">
      <span data-testid="recall-paths">
        paths：{{ props.item.paths.length ? props.item.paths.join(" / ") : "—" }}
      </span>
      <span data-testid="recall-best-rank">
        best_rank：{{ props.item.best_rank ?? "—" }}
      </span>
    </div>

    <div
      v-if="props.item.annotation"
      class="recall-annotation"
      data-testid="recall-card-annotation"
    >
      {{ props.item.annotation }}
    </div>
  </article>
</template>
