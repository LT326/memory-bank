<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";

import type { ChatTurn } from "../state/sessionStore";
import { formatDuration } from "../utils/format";
import RecallBlock from "./RecallBlock.vue";

const props = defineProps<{ turn: ChatTurn }>();

const reasoningOpen = ref(false);
const reasoningStartedAt = ref<number | null>(null);
const frozenReasoningMs = ref<number | null>(null);
const now = ref(Date.now());
let timer: ReturnType<typeof setInterval> | null = null;

const isThinking = computed(
  () =>
    props.turn.status === "streaming" &&
    props.turn.reasoningText !== "" &&
    props.turn.assistantText === "" &&
    props.turn.reasoningMs === null,
);

function stopTimer(): void {
  if (timer !== null) {
    clearInterval(timer);
    timer = null;
  }
}

function startTimer(): void {
  stopTimer();
  now.value = Date.now();
  timer = setInterval(() => {
    now.value = Date.now();
  }, 100);
}

watch(
  () => props.turn.reasoningText,
  (text) => {
    if (text && reasoningStartedAt.value === null) {
      reasoningStartedAt.value = Date.now();
    }
  },
  { immediate: true },
);

watch(
  () => props.turn.assistantText,
  (text) => {
    if (text && reasoningStartedAt.value !== null && frozenReasoningMs.value === null) {
      frozenReasoningMs.value = Math.max(0, Date.now() - reasoningStartedAt.value);
    }
  },
);

watch(
  isThinking,
  (thinking) => {
    if (thinking) {
      startTimer();
    } else {
      stopTimer();
    }
  },
  { immediate: true },
);

onBeforeUnmount(stopTimer);

const reasoningHeaderText = computed(() => {
  if (isThinking.value) {
    const elapsed =
      reasoningStartedAt.value === null ? 0 : Math.max(0, now.value - reasoningStartedAt.value);
    return `思考中…（${(elapsed / 1000).toFixed(1)} 秒）`;
  }
  if (props.turn.reasoningMs !== null) {
    return `已思考 ${formatDuration(props.turn.reasoningMs)}`;
  }
  if (frozenReasoningMs.value !== null) {
    return `已思考 ${formatDuration(frozenReasoningMs.value)}`;
  }
  return reasoningOpen.value ? "思考内容（点击收起）" : "思考内容（点击展开）";
});

const showAssistantBubble = computed(
  () =>
    props.turn.status !== "error" &&
    (props.turn.assistantText !== "" || props.turn.status === "streaming"),
);
const showReasoning = computed(() => props.turn.reasoningText !== "");
</script>

<template>
  <div class="chat-turn" data-testid="chat-turn">
    <div v-if="props.turn.userText" class="bubble bubble-user" data-testid="user-bubble">
      {{ props.turn.userText }}
    </div>

    <div v-if="showReasoning" class="reasoning-block" data-testid="reasoning-block">
      <button
        type="button"
        class="collapse-header reasoning-header"
        data-testid="reasoning-header"
        :aria-expanded="reasoningOpen"
        @click="reasoningOpen = !reasoningOpen"
      >
        {{ reasoningHeaderText }}
      </button>
      <div v-if="reasoningOpen" class="reasoning-body" data-testid="reasoning-body">
        {{ props.turn.reasoningText }}
      </div>
    </div>

    <div
      v-if="showAssistantBubble"
      class="bubble bubble-assistant"
      data-testid="assistant-bubble"
    >
      {{ props.turn.assistantText
      }}<span v-if="props.turn.status === 'streaming'" class="cursor" aria-hidden="true">▍</span>
    </div>

    <div
      v-if="props.turn.error"
      class="bubble bubble-error"
      data-testid="error-bubble"
      role="alert"
    >
      {{ props.turn.error.message }}
    </div>

    <div
      v-if="props.turn.status === 'done' && props.turn.elapsedMs !== null"
      class="turn-meta"
      data-testid="elapsed"
    >
      用时 {{ formatDuration(props.turn.elapsedMs) }}
    </div>

    <RecallBlock v-if="props.turn.recall" :recall="props.turn.recall" />
  </div>
</template>
