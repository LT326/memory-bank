<script setup lang="ts">
import { loadSessions, selectSession, sessionState, startNewSession } from "../state/sessionStore";

function displayTitle(title: string | null): string {
  const trimmed = title?.trim();
  return trimmed ? trimmed : "未命名会话";
}
</script>

<template>
  <aside
    class="session-sidebar"
    data-testid="session-sidebar"
    aria-label="会话列表"
    :data-loading="String(sessionState.loadingSessions)"
  >
    <div class="session-sidebar-head">
      <span class="session-sidebar-title">会话</span>
      <button
        type="button"
        class="ghost-button"
        data-testid="new-session"
        :disabled="sessionState.streaming"
        @click="startNewSession"
      >
        新会话
      </button>
    </div>

    <div v-if="sessionState.sessionsError" class="inline-error" data-testid="sessions-error">
      <span>{{ sessionState.sessionsError }}</span>
      <button type="button" class="link-button" @click="loadSessions">重试</button>
    </div>
    <div
      v-else-if="sessionState.loadingSessions && sessionState.sessions.length === 0"
      class="placeholder"
    >
      加载中…
    </div>
    <div v-else-if="sessionState.sessions.length === 0" class="placeholder">暂无会话</div>
    <ul v-else class="session-list">
      <li v-for="session in sessionState.sessions" :key="session.id">
        <button
          type="button"
          class="session-item"
          :class="{ 'session-item-active': session.id === sessionState.currentSessionId }"
          data-testid="session-item"
          :data-session-id="session.id"
          :aria-current="session.id === sessionState.currentSessionId ? 'true' : undefined"
          :disabled="sessionState.streaming"
          @click="selectSession(session.id)"
        >
          {{ displayTitle(session.title) }}
        </button>
      </li>
    </ul>
  </aside>
</template>
