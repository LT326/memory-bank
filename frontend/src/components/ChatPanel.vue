<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";

import {
  bootstrapChat,
  cancelChatStream,
  selectSession,
  sendMessage,
  sessionState,
  setDeepThinking,
} from "../state/sessionStore";
import ChatMessage from "./ChatMessage.vue";
import SessionSidebar from "./SessionSidebar.vue";

const draft = ref("");
const canSend = computed(() => !sessionState.streaming && draft.value.trim().length > 0);
const thinkingOn = computed({
  get: () => sessionState.deepThinkingEnabled,
  set: (value: boolean) => setDeepThinking(value),
});

onMounted(() => {
  void bootstrapChat();
});

onBeforeUnmount(() => {
  cancelChatStream();
});

function submit(): void {
  if (sessionState.streaming) {
    return;
  }
  const trimmed = draft.value.trim();
  if (!trimmed) {
    return;
  }
  draft.value = "";
  void sendMessage(trimmed);
}

function onKeydown(event: KeyboardEvent): void {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submit();
  }
}
</script>

<template>
  <div class="chat-layout" :data-persona-loaded="String(sessionState.personaLoaded)">
    <SessionSidebar />
    <div class="chat-main">
      <div class="chat-toolbar">
        <label class="thinking-toggle">
          <input v-model="thinkingOn" type="checkbox" data-testid="thinking-toggle" :disabled="sessionState.streaming" />
          <span>深度思考</span>
        </label>
      </div>

      <div class="chat-messages" data-testid="chat-messages">
        <div v-if="sessionState.historyError" class="inline-error" data-testid="history-error">
          <span>{{ sessionState.historyError }}</span>
          <button
            v-if="sessionState.currentSessionId !== null"
            type="button"
            class="link-button"
            @click="selectSession(sessionState.currentSessionId)"
          >
            重试
          </button>
        </div>
        <div v-else-if="sessionState.loadingHistory" class="placeholder">加载历史消息…</div>
        <div v-else-if="sessionState.turns.length === 0" class="chat-empty">
          开始一段新对话吧。
        </div>
        <ChatMessage v-for="turn in sessionState.turns" :key="turn.key" :turn="turn" />
      </div>

      <form class="chat-input-row" @submit.prevent="submit">
        <textarea
          v-model="draft"
          class="chat-input"
          data-testid="chat-input"
          rows="2"
          placeholder="输入消息，Enter 发送，Shift+Enter 换行"
          :disabled="sessionState.streaming"
          @keydown="onKeydown"
        ></textarea>
        <button type="submit" class="send-button" data-testid="send-button" :disabled="!canSend">
          发送
        </button>
      </form>
    </div>
  </div>
</template>
