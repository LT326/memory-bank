import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const FRONTEND_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BACKEND_DIR = path.resolve(FRONTEND_DIR, "..", "backend");
const BACKEND_TARGET = process.env.VITE_PROXY_TARGET ?? "http://127.0.0.1:8000";
const FRONTEND_URL = "http://127.0.0.1:5173/";

const TAB_KEYS = ["profile", "short_term", "search", "reflection", "persona"];
const TAB_LABELS = {
  profile: "用户档案",
  short_term: "短期记忆",
  search: "情景检索",
  reflection: "反思画像",
  persona: "人设设置",
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function attachLogs(child, label) {
  const state = { text: "" };
  const collect = (chunk) => {
    state.text = `${state.text}${String(chunk)}`.slice(-8000);
  };
  child.stdout?.on("data", collect);
  child.stderr?.on("data", collect);
  child.on("error", (error) => {
    collect(`[spawn ${label} error] ${error.message}\n`);
  });
  return state;
}

function stopChild(child) {
  if (!child || child.exitCode !== null) {
    return;
  }
  if (process.platform === "win32") {
    spawnSync("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore" });
  } else {
    child.kill("SIGTERM");
  }
}

function buildFailureMessage(prefix, logs) {
  const tail = logs.text.trim();
  if (!tail) {
    return prefix;
  }
  return `${prefix}\n--- 子进程尾部输出 ---\n${tail.slice(-2000)}`;
}

async function isBackendReady() {
  try {
    const response = await fetch(`${BACKEND_TARGET}/api/health`, {
      signal: AbortSignal.timeout(8000),
    });
    return response.ok;
  } catch {
    return false;
  }
}

async function ensureBackend(children) {
  if (await isBackendReady()) {
    console.log(`复用已运行的后端：${BACKEND_TARGET}`);
    return { spawned: false, logs: null };
  }
  console.log(`拉起后端：uv run python -m app.main（cwd=${BACKEND_DIR}）`);
  const child = spawn("uv", ["run", "python", "-m", "app.main"], {
    cwd: BACKEND_DIR,
    env: { ...process.env },
    stdio: ["ignore", "pipe", "pipe"],
  });
  const logs = attachLogs(child, "backend");
  let spawnError = null;
  child.once("error", (error) => {
    spawnError = error;
  });
  children.push(child);
  const deadline = Date.now() + 45000;
  while (Date.now() < deadline) {
    if (spawnError) {
      throw new Error(`无法启动后端进程：${spawnError.message}（请确认已安装 uv 并在 PATH 中）`);
    }
    if (child.exitCode !== null) {
      throw new Error(buildFailureMessage(`后端进程提前退出（code=${child.exitCode}）`, logs));
    }
    if (await isBackendReady()) {
      await sleep(400);
      if (child.exitCode !== null) {
        throw new Error(
          buildFailureMessage(`后端进程启动后退出（code=${child.exitCode}）`, logs),
        );
      }
      if (await isBackendReady()) {
        console.log(`后端已就绪：${BACKEND_TARGET}`);
        return { spawned: true, logs };
      }
    }
    await sleep(500);
  }
  throw new Error(buildFailureMessage("等待后端 /api/health 就绪超时（45s）", logs));
}

async function ensureFrontend(children) {
  const viteBin = path.join(FRONTEND_DIR, "node_modules", "vite", "bin", "vite.js");
  if (!existsSync(viteBin)) {
    throw new Error(`未找到 ${viteBin}，请先在 frontend 目录执行 npm ci`);
  }
  const child = spawn(
    process.execPath,
    [viteBin, "--host", "127.0.0.1", "--port", "5173", "--strictPort"],
    {
      cwd: FRONTEND_DIR,
      env: { ...process.env, VITE_PROXY_TARGET: BACKEND_TARGET },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  const logs = attachLogs(child, "vite");
  let spawnError = null;
  child.once("error", (error) => {
    spawnError = error;
  });
  children.push(child);
  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    if (spawnError) {
      throw new Error(`无法启动 Vite dev：${spawnError.message}`);
    }
    if (child.exitCode !== null) {
      throw new Error(buildFailureMessage(`Vite dev 提前退出（code=${child.exitCode}）`, logs));
    }
    try {
      const response = await fetch(FRONTEND_URL, { signal: AbortSignal.timeout(2000) });
      if (response.ok) {
        console.log(`Vite dev 已就绪：${FRONTEND_URL}`);
        return;
      }
    } catch {
      // 等待 Vite 启动
    }
    await sleep(300);
  }
  throw new Error(buildFailureMessage("等待 Vite dev 就绪超时（30s）", logs));
}

function findBrowserPath() {
  const candidates = [
    process.env.SMOKE_BROWSER_PATH,
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    process.env.LOCALAPPDATA
      ? path.join(process.env.LOCALAPPDATA, "Microsoft", "Edge", "Application", "msedge.exe")
      : null,
    process.env.LOCALAPPDATA
      ? path.join(process.env.LOCALAPPDATA, "Google", "Chrome", "Application", "chrome.exe")
      : null,
  ].filter(Boolean);
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    "未找到可用浏览器：请设置 SMOKE_BROWSER_PATH 指向 msedge.exe 或 chrome.exe",
  );
}

function makeChecker() {
  const failures = [];
  return {
    failures,
    check(condition, message) {
      if (condition) {
        console.log(`PASS ${message}`);
      } else {
        failures.push(message);
        console.log(`FAIL ${message}`);
      }
    },
  };
}

async function waitForPage(page, predicate, timeoutMs, label, arg = null, intervalMs = 100) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ok = await page.evaluate(predicate, arg).catch(() => false);
    if (ok) {
      return;
    }
    await sleep(intervalMs);
  }
  throw new Error(`等待超时：${label}`);
}

function cleanupSessions(sessionIds) {
  if (sessionIds.length === 0) {
    return { sessions: 0, turns: 0, chunks: 0, facts: 0, jobs: 0 };
  }
  const script = [
    "import asyncio, json, sys",
    'sys.path.insert(0, "scripts")',
    "from app.event_loop import use_selector_event_loop",
    "use_selector_event_loop()",
    "from app.config import get_settings",
    "from app.db import close_pool",
    "import smoke_test",
    "async def main():",
    "    residue = await smoke_test._chat_probe_cleanup(get_settings(), json.loads(sys.argv[1]))",
    "    await close_pool()",
    "    print(json.dumps(residue))",
    "asyncio.run(main())",
  ].join("\n");
  const result = spawnSync("uv", ["run", "python", "-c", script, JSON.stringify(sessionIds)], {
    cwd: BACKEND_DIR,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    encoding: "utf-8",
  });
  if (result.status !== 0) {
    throw new Error(`清理临时会话失败：${result.stderr || result.stdout}`);
  }
  const lines = (result.stdout ?? "").trim().split(/\r?\n/);
  return JSON.parse(lines[lines.length - 1]);
}

async function waitForNewSessionId(existingIds, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${BACKEND_TARGET}/api/sessions`, {
        signal: AbortSignal.timeout(3000),
      });
      if (response.ok) {
        const body = await response.json();
        const created = (body.items ?? []).find((item) => !existingIds.includes(item.id));
        if (created) {
          return created.id;
        }
      }
    } catch {
      // 继续轮询
    }
    await sleep(100);
  }
  return null;
}

async function waitForTurnJobsDone(sessionId, timeoutMs = 120000) {
  const deadline = Date.now() + timeoutMs;
  let last = [];
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${BACKEND_TARGET}/api/memory/jobs?session_id=${sessionId}`, {
        signal: AbortSignal.timeout(5000),
      });
      if (response.ok) {
        const body = await response.json();
        last = (body.items ?? []).filter((item) => item.task_type === "turn");
        if (
          last.length > 0 &&
          last.every((item) => ["done", "failed", "partial"].includes(item.status))
        ) {
          return last;
        }
      }
    } catch {
      // 继续轮询
    }
    await sleep(1000);
  }
  const detail = last.map((item) => `${item.stage}:${item.status}`).join(", ");
  throw new Error(`等待 turn 记忆任务终态超时（${detail}）`);
}

async function installChatRecorder(page) {
  await page.evaluate(() => {
    const log = { assistantTexts: [], sawInputDisabled: false, sawThinking: false };
    window.__chatProbe = log;
    if (window.__chatProbeObserver) {
      window.__chatProbeObserver.disconnect();
    }
    const sample = () => {
      const turns = document.querySelectorAll('[data-testid="chat-turn"]');
      const last = turns[turns.length - 1];
      if (!last) {
        return;
      }
      const bubble = last.querySelector('[data-testid="assistant-bubble"]');
      const text = bubble ? (bubble.textContent || "").replace(/▍/g, "").trim() : "";
      if (text && log.assistantTexts[log.assistantTexts.length - 1] !== text) {
        log.assistantTexts.push(text);
      }
      const input = document.querySelector('[data-testid="chat-input"]');
      if (input && input.disabled) {
        log.sawInputDisabled = true;
      }
      const header = last.querySelector('[data-testid="reasoning-header"]');
      if (header && (header.textContent || "").includes("思考中…")) {
        log.sawThinking = true;
      }
    };
    const observer = new MutationObserver(sample);
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
    });
    window.__chatProbeObserver = observer;
    sample();
  });
}

async function readChatRecorder(page) {
  return page.evaluate(() => ({
    assistantTexts: window.__chatProbe.assistantTexts,
    sawInputDisabled: window.__chatProbe.sawInputDisabled,
    sawThinking: window.__chatProbe.sawThinking,
  }));
}

async function probeChat({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  const { page, consoleErrors } = await openPage(browser);
  let sessionId = null;

  try {
    await page.goto(FRONTEND_URL, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 15000 });
    await waitForPage(
      page,
      () => {
        const layout = document.querySelector(".chat-layout");
        const sidebar = document.querySelector('[data-testid="session-sidebar"]');
        return (
          layout?.getAttribute("data-persona-loaded") === "true" &&
          sidebar?.getAttribute("data-loading") === "false"
        );
      },
      15000,
      "会话列表与 persona 初始加载完成",
    );
    const baselineSessions = await page.locator('[data-testid="session-item"]').count();
    const baselineSessionIds = await fetch(`${BACKEND_TARGET}/api/sessions`, {
      signal: AbortSignal.timeout(3000),
    })
      .then((response) => response.json())
      .then((body) => (body.items ?? []).map((item) => item.id))
      .catch(() => []);

    const toggle = page.locator('[data-testid="thinking-toggle"]');
    if (await toggle.isChecked()) {
      await toggle.uncheck();
    }
    await installChatRecorder(page);
    await page.fill('[data-testid="chat-input"]', "你好，请用一句话回复我。");
    await page.press('[data-testid="chat-input"]', "Enter");

    const createdSessionId = await waitForNewSessionId(baselineSessionIds, 15000);
    if (createdSessionId !== null) {
      sessionId = createdSessionId;
    }

    await waitForPage(
      page,
      () => {
        const turns = [...document.querySelectorAll('[data-testid="chat-turn"]')];
        const last = turns[turns.length - 1];
        const input = document.querySelector('[data-testid="chat-input"]');
        return !!last && !!last.querySelector('[data-testid="elapsed"]') && !!input && !input.disabled;
      },
      180000,
      "turn1 流式完成",
    );
    await sleep(150);

    const rec1 = await readChatRecorder(page);
    const lastTurn1 = page.locator('[data-testid="chat-turn"]').last();
    const assistantText1 = (await lastTurn1.locator('[data-testid="assistant-bubble"]').innerText()).trim();
    const elapsedText1 = (await lastTurn1.locator('[data-testid="elapsed"]').innerText()).trim();
    const thinkingBlocks1 = await lastTurn1.locator('[data-testid="reasoning-block"]').count();
    console.log(
      `turn1 采样：assistant 文本快照 ${rec1.assistantTexts.length} 次，输入锁定=${rec1.sawInputDisabled}`,
    );
    console.log(`turn1 回复：${assistantText1.slice(0, 60)}`);
    console.log(`turn1 耗时：${elapsedText1}`);
    check(rec1.sawInputDisabled, "turn1 流式期间输入框处于锁定状态");
    check(
      rec1.assistantTexts.length >= 2,
      `turn1 assistant 气泡逐字出现（文本快照 ${rec1.assistantTexts.length} 次）`,
    );
    check(assistantText1.length > 0, "turn1 assistant 正文非空");
    check(thinkingBlocks1 === 0, "turn1 关闭深度思考时无思考块");
    check(/用时 \d+\.\d+ 秒/.test(elapsedText1), `turn1 显示耗时文本（${elapsedText1}）`);

    await waitForPage(
      page,
      (baseline) =>
        document.querySelectorAll('[data-testid="session-item"]').length === Number(baseline) + 1,
      15000,
      "侧栏新增会话",
      baselineSessions,
    );
    const sessionCount = await page.locator('[data-testid="session-item"]').count();
    const activeSession = page.locator('[data-testid="session-item"].session-item-active');
    const idAttr = await activeSession.getAttribute("data-session-id");
    sessionId = idAttr ? Number(idAttr) : null;
    console.log(`侧栏会话数：${sessionCount}（基线 ${baselineSessions}，本次新增 1，id=${sessionId}）`);
    check(
      sessionCount === baselineSessions + 1 && sessionId !== null && Number.isFinite(sessionId),
      `发送后侧栏新增 1 个会话并高亮当前会话（id=${sessionId}）`,
    );

    await installChatRecorder(page);
    if (!(await toggle.isChecked())) {
      await toggle.check();
    }
    await page.fill('[data-testid="chat-input"]', "我刚才那句话说了什么？请简短回答。");
    await page.press('[data-testid="chat-input"]', "Enter");

    await waitForPage(
      page,
      () => {
        const turns = [...document.querySelectorAll('[data-testid="chat-turn"]')];
        const last = turns[turns.length - 1];
        const header = last?.querySelector('[data-testid="reasoning-header"]');
        return !!header && (header.textContent || "").includes("思考中…");
      },
      180000,
      "turn2 出现思考中折叠头",
    );
    const thinkingHeaderDuring = (
      await page.locator('[data-testid="reasoning-header"]').last().innerText()
    ).trim();
    console.log(`turn2 流中折叠头：${thinkingHeaderDuring}`);
    check(thinkingHeaderDuring.includes("思考中…"), `turn2 流式期间显示「${thinkingHeaderDuring}」`);

    await waitForPage(
      page,
      () => {
        const turns = [...document.querySelectorAll('[data-testid="chat-turn"]')];
        const last = turns[turns.length - 1];
        const input = document.querySelector('[data-testid="chat-input"]');
        return (
          turns.length >= 2 &&
          !!last?.querySelector('[data-testid="elapsed"]') &&
          !!input &&
          !input.disabled
        );
      },
      180000,
      "turn2 流式完成",
    );
    await sleep(150);

    const rec2 = await readChatRecorder(page);
    const lastTurn2 = page.locator('[data-testid="chat-turn"]').last();
    const headerAfter = (
      await lastTurn2.locator('[data-testid="reasoning-header"]').innerText()
    ).trim();
    console.log(`turn2 完成后折叠头：${headerAfter}`);
    check(rec2.sawThinking, "turn2 流式期间观察到「思考中…」状态");
    check(/^已思考 \d+\.\d+ 秒$/.test(headerAfter), `turn2 完成后折叠头收成「已思考 X.X 秒」（${headerAfter}）`);
    const bodyBeforeClick = await lastTurn2.locator('[data-testid="reasoning-body"]').count();
    check(bodyBeforeClick === 0, "turn2 思考内容默认折叠");
    await lastTurn2.locator('[data-testid="reasoning-header"]').click();
    await lastTurn2
      .locator('[data-testid="reasoning-body"]')
      .waitFor({ state: "visible", timeout: 5000 });
    const reasoningText = (
      await lastTurn2.locator('[data-testid="reasoning-body"]').innerText()
    ).trim();
    console.log(
      `turn2 展开思维链：${reasoningText.slice(0, 60)}${reasoningText.length > 60 ? "…" : ""}`,
    );
    check(reasoningText.length > 0, `turn2 点击展开可见思维链文本（长度 ${reasoningText.length}）`);

    await page.reload({ waitUntil: "load" });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 15000 });
    const sessionLocator = page.locator(
      `[data-testid="session-item"][data-session-id="${sessionId}"]`,
    );
    await sessionLocator.waitFor({ state: "visible", timeout: 15000 });
    await sessionLocator.click();
    await waitForPage(
      page,
      () => document.querySelectorAll('[data-testid="chat-turn"]').length === 2,
      15000,
      "刷新后历史 2 轮渲染",
    );
    const historyStats = await page.evaluate(() => ({
      userBubbles: document.querySelectorAll('[data-testid="user-bubble"]').length,
      assistantBubbles: document.querySelectorAll('[data-testid="assistant-bubble"]').length,
      reasoningHeaders: [...document.querySelectorAll('[data-testid="reasoning-header"]')].map(
        (el) => (el.textContent || "").trim(),
      ),
      reasoningBodies: document.querySelectorAll('[data-testid="reasoning-body"]').length,
      elapsed: document.querySelectorAll('[data-testid="elapsed"]').length,
    }));
    console.log(
      `刷新后历史：user=${historyStats.userBubbles} assistant=${historyStats.assistantBubbles} 思考头=${JSON.stringify(historyStats.reasoningHeaders)}`,
    );
    check(
      historyStats.userBubbles === 2 && historyStats.assistantBubbles === 2,
      "刷新页面后历史恢复 2 轮 4 条消息",
    );
    check(
      historyStats.reasoningHeaders.includes("思考内容（点击展开）") &&
        historyStats.reasoningBodies === 0,
      "历史思考块默认折叠且标题为「思考内容（点击展开）」",
    );
    check(historyStats.elapsed === 0, "历史消息不显示耗时");
    await page.locator('[data-testid="reasoning-header"]').first().click();
    await page
      .locator('[data-testid="reasoning-body"]')
      .first()
      .waitFor({ state: "visible", timeout: 5000 });
    const histReasoning = (
      await page.locator('[data-testid="reasoning-body"]').first().innerText()
    ).trim();
    check(histReasoning.length > 0, `历史思考块点击可展开（长度 ${histReasoning.length}）`);

    await page.click('[data-testid="new-session"]');
    await waitForPage(
      page,
      () =>
        document.querySelectorAll('[data-testid="chat-turn"]').length === 0 &&
        document.querySelectorAll('[data-testid="session-item"].session-item-active').length === 0,
      5000,
      "新会话清空消息",
    );
    check(true, "点击新会话清空消息并取消当前会话高亮");
    await sessionLocator.click();
    await waitForPage(
      page,
      () => document.querySelectorAll('[data-testid="chat-turn"]').length === 2,
      15000,
      "切换回历史会话",
    );
    check(true, "切换回历史会话恢复 2 轮消息");

    if (sessionId !== null) {
      const jobs = await waitForTurnJobsDone(sessionId, 120000);
      console.log(`turn 记忆任务终态：${jobs.map((job) => `${job.stage}:${job.status}`).join(", ")}`);
    }
  } finally {
    if (sessionId !== null) {
      try {
        const residue = cleanupSessions([sessionId]);
        const clean = Object.values(residue).every((value) => value === 0);
        check(clean, `清理后 sessions/turns/chunks/facts/jobs 残留均为 0：${JSON.stringify(residue)}`);
      } catch (error) {
        check(false, `清理临时会话失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
    if (consoleErrors.length > 0) {
      console.log(consoleErrors.join("\n"));
    }
  }
  return checker;
}

async function openPage(browser) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") {
      consoleErrors.push(message.text());
    }
  });
  page.on("pageerror", (error) => {
    consoleErrors.push(`pageerror: ${error.message}`);
  });
  return { context, page, consoleErrors };
}

async function probeSkeleton({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  const { page, consoleErrors } = await openPage(browser);
  await page.goto(FRONTEND_URL, { waitUntil: "load" });
  await page.waitForSelector('[data-testid="tab-profile"]', { timeout: 15000 });

  const title = await page.title();
  check(title.includes("Memory Bank"), `页面标题：${title}`);

  const labels = [];
  for (const key of TAB_KEYS) {
    const tab = page.locator(`[data-testid="tab-${key}"]`);
    const visible = await tab.isVisible();
    const text = (await tab.innerText()).trim();
    labels.push(text);
    check(visible && text === TAB_LABELS[key], `Tab ${key} 可见且文案为「${TAB_LABELS[key]}」（实际「${text}」）`);
    await tab.click();
    const selected = await tab.getAttribute("aria-selected");
    const panel = page.locator(`[data-testid="panel-${key}"]`);
    const panelVisible = await panel.isVisible();
    const panelText = (await panel.innerText()).trim();
    check(
      selected === "true" && panelVisible && panelText.includes(TAB_LABELS[key]),
      `点击 Tab ${key} 后 aria-selected=true 且面板显示「${TAB_LABELS[key]}」`,
    );
  }

  const health = await page.evaluate(async () => {
    const response = await fetch("/api/health");
    const body = await response.json().catch(() => null);
    return {
      status: response.status,
      acao: response.headers.get("access-control-allow-origin"),
      body,
    };
  });
  const hasShape =
    typeof health.body === "object" &&
    health.body !== null &&
    typeof health.body.status === "string" &&
    typeof health.body.checks === "object" &&
    health.body.checks !== null;
  check(health.status === 200 && hasShape, `经 5173 代理 GET /api/health → ${health.status} status=${health.body?.status}`);
  check(health.acao === null, `代理响应无 Access-Control-Allow-Origin（实际：${String(health.acao)}）`);
  check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
  if (consoleErrors.length > 0) {
    console.log(consoleErrors.join("\n"));
  }
  return checker;
}

function seedProfileProbe() {
  const script = [
    "import asyncio, json",
    "from app.event_loop import use_selector_event_loop",
    "use_selector_event_loop()",
    "from app.db import close_pool, connection, transaction",
    "async def main():",
    "    async with connection() as conn, transaction(conn), conn.cursor() as cur:",
    '        await cur.execute("INSERT INTO sessions (title) VALUES (%s) RETURNING id", ("web profile probe",))',
    "        session_id = int((await cur.fetchone())[0])",
    '        await cur.execute("INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) RETURNING id", (session_id,))',
    "        turn_id = int((await cur.fetchone())[0])",
    "        await cur.execute(",
    '            "INSERT INTO messages (turn_id, role, content) VALUES (%s, %s, %s), (%s, %s, %s)",',
    '            (turn_id, "user", "我叫小明，住在杭州，喜欢吃苹果。", turn_id, "assistant", "你好，小明。"),',
    "        )",
    "        fact_ids = []",
    "        seeds = [",
    '            ("user", "name", "小明", "active", "我叫小明", 2, 1),',
    '            ("user", "city", "杭州", "superseded", "我住在杭州", 1, 0),',
    '            ("user", "likes", "苹果", "retracted", "我喜欢吃苹果", 1, 0),',
    "        ]",
    "        for subject, predicate, obj, status, quote, confirm_count, recall_count in seeds:",
    "            await cur.execute(",
    '                "INSERT INTO facts (subject, predicate, object, status, retracted_at, evidence_turn_id, evidence_quote, confirm_count, recall_count) "',
    `                "VALUES (%s, %s, %s, %s, CASE WHEN %s = 'retracted' THEN now() ELSE NULL END, %s, %s, %s, %s) RETURNING id",`,
    "                (subject, predicate, obj, status, status, turn_id, quote, confirm_count, recall_count),",
    "            )",
    "            fact_ids.append(int((await cur.fetchone())[0]))",
    "    await close_pool()",
    '    print(json.dumps({"session_id": session_id, "turn_id": turn_id, "fact_ids": fact_ids}))',
    "asyncio.run(main())",
  ].join("\n");
  const result = spawnSync("uv", ["run", "python", "-c", script], {
    cwd: BACKEND_DIR,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    encoding: "utf-8",
  });
  if (result.status !== 0) {
    throw new Error(`预置档案探针数据失败：${result.stderr || result.stdout}`);
  }
  const lines = (result.stdout ?? "").trim().split(/\r?\n/);
  return JSON.parse(lines[lines.length - 1]);
}

async function probeProfile({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  let seed = null;
  let page = null;
  let consoleErrors = [];

  try {
    seed = seedProfileProbe();
    const opened = await openPage(browser);
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    const activeId = seed.fact_ids[0];
    const activeBefore = await fetch(`${BACKEND_TARGET}/api/memory/profile?status=active`, {
      signal: AbortSignal.timeout(5000),
    }).then((response) => response.json());
    const activeBeforeCount = (activeBefore.items ?? []).length;

    await page.goto(FRONTEND_URL, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="profile-tab"]', { timeout: 15000 });
    await waitForPage(
      page,
      () =>
        document.querySelectorAll('[data-testid="fact-card"]').length === 3 &&
        !document.querySelector('[data-testid="profile-loading"]'),
      15000,
      "档案 3 张卡片加载",
    );

    const cardInfo = await page.evaluate(() =>
      [...document.querySelectorAll('[data-testid="fact-card"]')].map((card) => ({
        id: Number(card.getAttribute("data-fact-id")),
        status: card.getAttribute("data-status"),
        badge: (card.querySelector('[data-testid="fact-status"]')?.textContent || "").trim(),
        inactive: card.classList.contains("fact-card-inactive"),
        details: !!card.querySelector('[data-testid="fact-details"]'),
      })),
    );
    console.log(`档案卡片顺序：${cardInfo.map((card) => `${card.status}(${card.badge})`).join(" → ")}`);
    check(cardInfo.length === 3, "档案 Tab 渲染 3 张卡片");
    check(
      cardInfo[0]?.status === "active" &&
        cardInfo[0]?.badge === "有效" &&
        !cardInfo[0]?.inactive,
      "active 卡片排在最前、徽标为「有效」且不灰显",
    );
    const supersededInfo = cardInfo.find((card) => card.status === "superseded");
    const retractedInfo = cardInfo.find((card) => card.status === "retracted");
    check(
      !!supersededInfo && supersededInfo.badge === "已替代" && supersededInfo.inactive,
      "superseded 卡片徽标为「已替代」且灰显",
    );
    check(
      !!retractedInfo && retractedInfo.badge === "已撤回" && retractedInfo.inactive,
      "retracted 卡片徽标为「已撤回」且灰显",
    );
    check(
      !!supersededInfo && !supersededInfo.details && !!retractedInfo && !retractedInfo.details,
      "非 active 卡片默认折叠详情",
    );

    const activeCard = page.locator(`[data-testid="fact-card"][data-fact-id="${activeId}"]`);
    const activeQuote = (await activeCard.locator('[data-field="evidence_quote"]').innerText()).trim();
    check(activeQuote.includes("我叫小明"), `active 卡片默认展开可见证据原句：「${activeQuote}」`);

    const supersededCard = page.locator(
      `[data-testid="fact-card"][data-fact-id="${supersededInfo.id}"]`,
    );
    await supersededCard.locator('[data-testid="fact-toggle"]').click();
    await supersededCard
      .locator('[data-testid="fact-details"]')
      .waitFor({ state: "visible", timeout: 5000 });
    const supersededQuote = (
      await supersededCard.locator('[data-field="evidence_quote"]').innerText()
    ).trim();
    check(
      supersededQuote.includes("我住在杭州"),
      `superseded 卡片点击展开可见证据原句：「${supersededQuote}」`,
    );

    const retractedCard = page.locator(
      `[data-testid="fact-card"][data-fact-id="${retractedInfo.id}"]`,
    );
    await retractedCard.locator('[data-testid="fact-toggle"]').click();
    await retractedCard
      .locator('[data-testid="fact-details"]')
      .waitFor({ state: "visible", timeout: 5000 });
    const retractedQuote = (
      await retractedCard.locator('[data-field="evidence_quote"]').innerText()
    ).trim();
    check(
      retractedQuote.includes("我喜欢吃苹果"),
      `retracted 卡片点击展开可见证据原句：「${retractedQuote}」`,
    );

    await page.click('[data-testid="profile-filter-retracted"]');
    await waitForPage(
      page,
      () =>
        document.querySelectorAll('[data-testid="fact-card"]').length === 1 &&
        document.querySelector('[data-testid="fact-card"]')?.getAttribute("data-status") ===
          "retracted",
      10000,
      "筛选已撤回只剩 1 张",
    );
    console.log("筛选「已撤回」后卡片数：1（status=retracted）");
    check(true, "筛选已撤回后只剩 1 张 retracted 卡片");

    await page.click('[data-testid="profile-filter-all"]');
    await waitForPage(
      page,
      () => document.querySelectorAll('[data-testid="fact-card"]').length === 3,
      10000,
      "切回全部 3 张",
    );
    console.log("切回「全部」后卡片数：3");
    check(true, "切回全部后恢复 3 张卡片");

    await activeCard.locator('[data-testid="delete-button"]').click();
    await activeCard
      .locator('[data-testid="confirm-delete"]')
      .waitFor({ state: "visible", timeout: 5000 });
    const cancelVisible = await activeCard.locator('[data-testid="cancel-delete"]').isVisible();
    check(cancelVisible, "点击撤回出现内联二次确认（确认撤回 / 取消）");

    await activeCard.locator('[data-testid="confirm-delete"]').click();
    await waitForPage(
      page,
      (id) => {
        const card = document.querySelector(`[data-testid="fact-card"][data-fact-id="${id}"]`);
        return !!card && card.getAttribute("data-status") === "retracted";
      },
      10000,
      "卡片原地变为 retracted",
      activeId,
    );
    const afterCard = await page.evaluate((id) => {
      const card = document.querySelector(`[data-testid="fact-card"][data-fact-id="${id}"]`);
      return {
        status: card?.getAttribute("data-status"),
        inactive: card?.classList.contains("fact-card-inactive"),
        badge: (card?.querySelector('[data-testid="fact-status"]')?.textContent || "").trim(),
      };
    }, activeId);
    console.log(
      `确认撤回后卡片：status=${afterCard.status} 徽标=${afterCard.badge} 灰显=${afterCard.inactive}`,
    );
    check(
      afterCard.status === "retracted" && afterCard.inactive && afterCard.badge === "已撤回",
      "确认撤回后卡片原地变已撤回并灰显",
    );

    await activeCard.locator('[data-testid="fact-toggle"]').click();
    await activeCard
      .locator('[data-testid="fact-details"]')
      .waitFor({ state: "visible", timeout: 5000 });
    const retractedAtText = (await activeCard.locator('[data-field="retracted_at"]').innerText()).trim();
    check(
      retractedAtText !== "—" && retractedAtText.length > 0,
      `卡片详情 retracted_at 已有值：${retractedAtText}`,
    );

    const profileAll = await fetch(`${BACKEND_TARGET}/api/memory/profile`, {
      signal: AbortSignal.timeout(5000),
    }).then((response) => response.json());
    const activeAfter = await fetch(`${BACKEND_TARGET}/api/memory/profile?status=active`, {
      signal: AbortSignal.timeout(5000),
    }).then((response) => response.json());
    const target = (profileAll.items ?? []).find((item) => item.id === activeId);
    const activeAfterCount = (activeAfter.items ?? []).length;
    console.log(
      `接口复查：id=${activeId} status=${target?.status} active 列表条数 ${activeBeforeCount} → ${activeAfterCount}`,
    );
    check(
      target?.status === "retracted" && Boolean(target?.retracted_at),
      `接口复查 profile 中 id=${activeId} 状态为 retracted 且 retracted_at 非空`,
    );
    check(
      !(activeAfter.items ?? []).some((item) => item.id === activeId) &&
        activeAfterCount === activeBeforeCount - 1,
      `接口复查 active 列表不含该 id（active 条数 ${activeBeforeCount} → ${activeAfterCount}）`,
    );
  } finally {
    if (seed !== null) {
      try {
        const residue = cleanupSessions([seed.session_id]);
        const clean = Object.values(residue).every((value) => value === 0);
        check(clean, `清理后 sessions/turns/chunks/facts/jobs 残留均为 0：${JSON.stringify(residue)}`);
      } catch (error) {
        check(false, `清理档案探针数据失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
    if (consoleErrors.length > 0) {
      console.log(consoleErrors.join("\n"));
    }
  }
  return checker;
}

async function createProbeSession(title) {
  const response = await fetch(`${BACKEND_TARGET}/api/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
    signal: AbortSignal.timeout(5000),
  });
  if (!response.ok) {
    throw new Error(`创建探针会话失败：HTTP ${response.status} ${await response.text()}`);
  }
  const body = await response.json();
  return Number(body.id);
}

async function postChatDone(sessionId, message) {
  const response = await fetch(`${BACKEND_TARGET}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ session_id: sessionId, message, deep_thinking: false }),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) {
    throw new Error(`/api/chat 失败：HTTP ${response.status} ${await response.text()}`);
  }
  const text = await response.text();
  const events = [];
  for (const frame of text.split(/\r?\n\r?\n/)) {
    const lines = frame.split(/\r?\n/);
    let eventName = "";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (eventName && dataLines.length > 0) {
      events.push({ event: eventName, data: JSON.parse(dataLines.join("\n")) });
    }
  }
  const done = events.find((item) => item.event === "done");
  if (!done) {
    const errorEvent = events.find((item) => item.event === "error");
    throw new Error(`/api/chat 未收到 done：${JSON.stringify(errorEvent?.data ?? events)}`);
  }
  return { events, done: done.data };
}

async function probeSearch({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  let sessionId = null;
  let page = null;
  let consoleErrors = [];

  try {
    sessionId = await createProbeSession("web search probe");
    const chatResult = await postChatDone(sessionId, "我最近在玩 Balatro，周末喜欢去爬山。");
    check(
      chatResult.done.finish_reason === "stop",
      `/api/chat 完成 finish_reason=${chatResult.done.finish_reason}`,
    );

    const jobs = await waitForTurnJobsDone(sessionId, 90000);
    const jobSummary = jobs.map((job) => `${job.stage}:${job.status}`).join(", ");
    console.log(`job 等待结果：${jobSummary}`);
    check(
      jobs.length === 4 && jobs.every((job) => job.status === "done"),
      "该轮 4 个 turn stage 全部 done",
    );

    const opened = await openPage(browser);
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    await page.goto(FRONTEND_URL, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="tab-search"]', { timeout: 15000 });
    await page.click('[data-testid="tab-search"]');
    await page.waitForSelector('[data-testid="search-input"]', { timeout: 15000 });

    await page.fill('[data-testid="search-input"]', "Balatro");
    await page.press('[data-testid="search-input"]', "Enter");
    await waitForPage(
      page,
      () => {
        const query = document.querySelector('[data-testid="search-query"]');
        const cards = document.querySelectorAll('[data-testid="search-recall-card"]');
        return (
          !!query &&
          (query.textContent || "").trim() === "Balatro" &&
          cards.length >= 1 &&
          !document.querySelector('[data-testid="search-loading"]')
        );
      },
      60000,
      "Balatro 搜索结果渲染",
    );

    const summary = await page.evaluate(() => ({
      query: (document.querySelector('[data-testid="search-query"]')?.textContent || "").trim(),
      queries: (document.querySelector('[data-testid="search-queries"]')?.textContent || "").trim(),
      timeRange: (
        document.querySelector('[data-testid="search-time-range"]')?.textContent || ""
      ).trim(),
      counts: (document.querySelector('[data-testid="search-counts"]')?.textContent || "").trim(),
    }));
    const cards = await page.evaluate(() =>
      [...document.querySelectorAll('[data-testid="search-recall-card"]')].map((card) => ({
        kind: card.getAttribute("data-kind"),
        selected: card.getAttribute("data-selected"),
        kept: card.getAttribute("data-kept-by-floor"),
        text: (card.querySelector('[data-testid="recall-card-text"]')?.textContent || "").trim(),
        meta: (
          card.querySelector('[data-testid="recall-card-meta"]')?.textContent || ""
        ).trim(),
        tags: [...card.querySelectorAll(".tag")].map((tag) => (tag.textContent || "").trim()),
        scores: Object.fromEntries(
          ["dense", "bm25", "bm25_raw", "rrf", "final"].map((label) => [
            label,
            (card.querySelector(`[data-score="${label}"]`)?.textContent || "").trim(),
          ]),
        ),
      })),
    );
    const selectedCount = cards.filter((card) => card.selected === "true").length;
    const rejectedCount = cards.filter((card) => card.kept === "false").length;
    console.log(`Balatro 搜索：query=${summary.query} 候选 ${cards.length} 条（top-k 入选 ${selectedCount}）`);
    console.log(`结果头部：检索式=${summary.queries} 时间窗=${summary.timeRange} 计数=${summary.counts}`);
    const firstScores = cards[0].scores;
    console.log(
      `首条候选分数行：dense=${firstScores.dense} bm25=${firstScores.bm25} bm25_raw=${firstScores.bm25_raw} rrf=${firstScores.rrf} final=${firstScores.final}`,
    );
    console.log(`首条候选原文摘录：${cards[0].text.slice(0, 60)}`);
    console.log(
      `门槛状态：未过门槛候选 ${rejectedCount} 条（本机 RETRIEVE_COSINE_FLOOR 留空时预期 0，该分支由单测覆盖）`,
    );

    check(summary.query === "Balatro" && summary.queries.includes("Balatro"), "结果头部显示 query 与检索式");
    check(
      summary.counts.includes(`候选 ${cards.length} 条`) && summary.counts.includes("top-k 入选"),
      `结果头部显示候选总数 / top-k 入选数 / 未过门槛数：${summary.counts}`,
    );
    check(cards.length >= 1, `Balatro 搜索返回候选 ≥ 1（实际 ${cards.length}）`);
    check(
      selectedCount >= 1 && cards.some((card) => card.tags.includes("top-k 入选")),
      `至少一条候选带「top-k 入选」标记（selected=${selectedCount}）`,
    );
    check(
      cards.every(
        (card) =>
          typeof card.scores.dense === "string" &&
          card.scores.dense.length > 0 &&
          card.scores.bm25.length > 0 &&
          card.scores.bm25_raw.length > 0 &&
          card.scores.rrf.length > 0 &&
          card.scores.final.length > 0,
      ),
      "候选卡片均可见 dense/bm25/bm25_raw/rrf/final 五个分值位",
    );
    check(
      /turn #\d+/.test(cards[0].meta) && /session #\d+/.test(cards[0].meta),
      `候选卡片可见 turn/session 信息：${cards[0].meta}`,
    );
    const probeCards = cards.filter((card) => card.meta.includes(`session #${sessionId}`));
    check(
      probeCards.length >= 1 &&
        probeCards.some((card) => card.text.includes("Balatro") || card.text.includes("爬山")),
      "至少一条本探针会话的候选原文含 Balatro 或 爬山",
    );

    await page.fill('[data-testid="search-input"]', "昨天 Balatro");
    await page.press('[data-testid="search-input"]', "Enter");
    await waitForPage(
      page,
      () => {
        const query = document.querySelector('[data-testid="search-query"]');
        return (
          !!query &&
          (query.textContent || "").trim() === "昨天 Balatro" &&
          !document.querySelector('[data-testid="search-loading"]')
        );
      },
      60000,
      "昨天 Balatro 搜索结果渲染",
    );
    const yesterdayRange = (
      await page.locator('[data-testid="search-time-range"]').innerText()
    ).trim();
    console.log(`昨天 Balatro 时间窗：${yesterdayRange}`);
    check(
      yesterdayRange !== "无时间窗" && yesterdayRange.includes("~"),
      `「昨天 Balatro」显示具体起止时间区间：${yesterdayRange}`,
    );
  } finally {
    if (sessionId !== null) {
      try {
        const residue = cleanupSessions([sessionId]);
        const clean = Object.values(residue).every((value) => value === 0);
        check(clean, `清理后 sessions/turns/chunks/facts/jobs 残留均为 0：${JSON.stringify(residue)}`);
      } catch (error) {
        check(false, `清理检索探针数据失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    if (page !== null) {
      check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
      if (consoleErrors.length > 0) {
        console.log(consoleErrors.join("\n"));
      }
    }
  }
  return checker;
}

function seedMemoryProbe() {
  const script = [
    "import asyncio, json",
    "from app.event_loop import use_selector_event_loop",
    "use_selector_event_loop()",
    "from app.db import close_pool, connection, transaction",
    "async def main():",
    "    async with connection() as conn, transaction(conn), conn.cursor() as cur:",
    '        await cur.execute("INSERT INTO sessions (title) VALUES (%s) RETURNING id", ("web memory probe",))',
    "        session_id = int((await cur.fetchone())[0])",
    "        first_turn_id = None",
    "        for turn_index in range(1, 11):",
    '            await cur.execute("INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) RETURNING id", (session_id, turn_index))',
    "            turn_id = int((await cur.fetchone())[0])",
    "            if first_turn_id is None:",
    "                first_turn_id = turn_id",
    "            await cur.execute(",
    '                "INSERT INTO messages (turn_id, role, content) VALUES (%s, %s, %s), (%s, %s, %s)",',
    '                (turn_id, "user", "第%d轮用户消息" % turn_index, turn_id, "assistant", "第%d轮助手回复" % turn_index),',
    "            )",
    "        await cur.execute(",
    '            "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, evidence_quote) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",',
    '            ("user", "name", "探针小明", "superseded", first_turn_id, "探针事实证据"),',
    "        )",
    "        fact_id = int((await cur.fetchone())[0])",
    "        await cur.execute(",
    '            "INSERT INTO summaries (session_id, version, range_start, range_end, topic, open_items, tone, stale, stale_reason) "',
    '            "VALUES (%s, 1, 1, 4, %s, %s, %s, false, NULL)",',
    '            (session_id, "旧话题", "旧未决事项", "平静"),',
    "        )",
    "        await cur.execute(",
    '            "INSERT INTO summaries (session_id, version, range_start, range_end, topic, open_items, tone, stale, stale_reason) "',
    '            "VALUES (%s, 2, 5, 8, %s, %s, %s, true, %s)",',
    '            (session_id, "新话题：周末爬山", "周末爬山计划", "轻松", fact_id),',
    "        )",
    "        await cur.execute(",
    '            "INSERT INTO reflections (session_id, version, range_start, range_end, content, stale, stale_reason) "',
    '            "VALUES (%s, 1, 1, 5, %s, false, NULL)",',
    '            (session_id, "第一版画像内容\\n第一版第二行"),',
    "        )",
    "        await cur.execute(",
    '            "INSERT INTO reflections (session_id, version, range_start, range_end, content, stale, stale_reason) "',
    '            "VALUES (%s, 2, 1, 10, %s, true, %s)",',
    '            (session_id, "最新画像内容\\n包含新偏好", fact_id),',
    "        )",
    "    await close_pool()",
    '    print(json.dumps({"session_id": session_id, "fact_id": fact_id}))',
    "asyncio.run(main())",
  ].join("\n");
  const result = spawnSync("uv", ["run", "python", "-c", script], {
    cwd: BACKEND_DIR,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    encoding: "utf-8",
  });
  if (result.status !== 0) {
    throw new Error(`预置记忆视图探针数据失败：${result.stderr || result.stdout}`);
  }
  const lines = (result.stdout ?? "").trim().split(/\r?\n/);
  return JSON.parse(lines[lines.length - 1]);
}

async function probeMemory({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  let seed = null;
  let page = null;
  let consoleErrors = [];

  try {
    seed = seedMemoryProbe();
    const opened = await openPage(browser);
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    await page.goto(FRONTEND_URL, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 15000 });
    await waitForPage(
      page,
      (id) => !!document.querySelector(`[data-testid="session-item"][data-session-id="${id}"]`),
      15000,
      "侧栏出现探针会话",
      seed.session_id,
    );
    const sessionItem = page.locator(
      `[data-testid="session-item"][data-session-id="${seed.session_id}"]`,
    );
    await sessionItem.click();
    await waitForPage(
      page,
      (id) =>
        document
          .querySelector(`[data-testid="session-item"][data-session-id="${id}"]`)
          ?.classList.contains("session-item-active") === true,
      5000,
      "选中探针会话",
      seed.session_id,
    );

    await page.click('[data-testid="tab-short_term"]');
    await page.waitForSelector('[data-testid="short-term-version"]', { timeout: 15000 });
    await waitForPage(
      page,
      () =>
        (document.querySelector('[data-testid="short-term-version"]')?.textContent || "").includes(
          "v2",
        ),
      15000,
      "短期记忆 v2 加载",
    );
    const versionText = (await page.locator('[data-testid="short-term-version"]').innerText()).trim();
    console.log(`短期记忆版本：${versionText}`);
    check(versionText === "当前摘要版本 v2", "短期记忆头部显示「当前摘要版本 v2」");

    const windowInfo = await page.evaluate(() => {
      const items = [...document.querySelectorAll('[data-testid="window-message"]')];
      const turns = items.map((el) => Number(el.getAttribute("data-turn-index")));
      return {
        count: items.length,
        turns,
        firstText: (items[0]?.textContent || "").trim(),
        lastText: (items[items.length - 1]?.textContent || "").trim(),
      };
    });
    const uniqueTurns = [...new Set(windowInfo.turns)];
    console.log(
      `短期窗口：${windowInfo.count} 条，首尾轮次 ${windowInfo.turns[0]}..${windowInfo.turns[windowInfo.turns.length - 1]}（轮次 ${uniqueTurns.join(",")}）`,
    );
    check(windowInfo.count === 16, "短期窗口恰为 16 条消息");
    check(
      windowInfo.turns[0] === 3 &&
        windowInfo.turns[windowInfo.turns.length - 1] === 10 &&
        !windowInfo.turns.includes(1) &&
        !windowInfo.turns.includes(2) &&
        uniqueTurns.join(",") === "3,4,5,6,7,8,9,10",
      "窗口覆盖第 3–10 轮且不含第 1–2 轮",
    );
    check(
      windowInfo.firstText.includes("第 3 轮 · 用户") &&
        windowInfo.lastText.includes("第 10 轮 · 助手"),
      "窗口项显示轮次与角色标签",
    );

    const summaryInfo = await page.evaluate(() => ({
      version: (document.querySelector('[data-testid="summary-version"]')?.textContent || "").trim(),
      range: (document.querySelector('[data-testid="summary-range"]')?.textContent || "").trim(),
      topic: (document.querySelector('[data-field="topic"]')?.textContent || "").trim(),
      openItems: (document.querySelector('[data-field="open_items"]')?.textContent || "").trim(),
      tone: (document.querySelector('[data-field="tone"]')?.textContent || "").trim(),
      stale: (document.querySelector('[data-testid="summary-stale"]')?.textContent || "").trim(),
    }));
    console.log(
      `摘要：${summaryInfo.version} ${summaryInfo.range} topic=${summaryInfo.topic} open_items=${summaryInfo.openItems} tone=${summaryInfo.tone}`,
    );
    console.log(`stale 警示：${summaryInfo.stale}`);
    check(
      summaryInfo.version === "v2" && summaryInfo.range.includes("5–8"),
      "摘要卡显示版本 v2 与覆盖区间 5–8",
    );
    check(
      summaryInfo.topic.includes("周末爬山") &&
        summaryInfo.openItems.includes("周末爬山计划") &&
        summaryInfo.tone === "轻松",
      "摘要卡显示 topic / open_items / tone 字段",
    );
    check(
      summaryInfo.stale === `摘要已失效，等待重算（原因 fact #${seed.fact_id}）`,
      "摘要 stale 警示包含 fact id",
    );

    await page.click('[data-testid="tab-reflection"]');
    await page.waitForSelector('[data-testid="reflection-latest-content"]', { timeout: 15000 });
    const reflectionInfo = await page.evaluate(() => {
      const contentEl = document.querySelector('[data-testid="reflection-latest-content"]');
      const historyItems = [...document.querySelectorAll('[data-testid="reflection-history-item"]')];
      return {
        latest: {
          version: (
            document.querySelector('[data-testid="reflection-latest-version"]')?.textContent || ""
          ).trim(),
          range: (
            document.querySelector('[data-testid="reflection-latest-range"]')?.textContent || ""
          ).trim(),
          content: contentEl?.textContent || "",
          stale: (
            document.querySelector('[data-testid="reflection-latest-stale"]')?.textContent || ""
          ).trim(),
        },
        historyCount: historyItems.length,
        historyVersions: historyItems.map((el) => el.getAttribute("data-version")),
        historyText: (historyItems[0]?.textContent || "").trim(),
        bodies: document.querySelectorAll('[data-testid="reflection-history-body"]').length,
      };
    });
    console.log(
      `反思最新版：${reflectionInfo.latest.version} ${reflectionInfo.latest.range} 历史版本 ${reflectionInfo.historyCount} 个（${reflectionInfo.historyVersions.join(",")}）`,
    );
    console.log(`反思最新版 stale 警示：${reflectionInfo.latest.stale}`);
    check(
      reflectionInfo.latest.version === "v2" && reflectionInfo.latest.range.includes("1–10"),
      "反思最新版显示 v2 与覆盖区间 1–10",
    );
    check(
      reflectionInfo.latest.content.includes("最新画像内容") &&
        reflectionInfo.latest.content.includes("包含新偏好") &&
        reflectionInfo.latest.content.includes("\n"),
      "反思最新版内容默认展开可见且保留换行",
    );
    check(
      reflectionInfo.latest.stale === `摘要已失效，等待重算（原因 fact #${seed.fact_id}）`,
      "反思最新版 stale 警示包含 fact id",
    );
    check(
      reflectionInfo.historyCount === 1 &&
        reflectionInfo.historyVersions[0] === "1" &&
        reflectionInfo.bodies === 0,
      "历史版本含 v1 折叠项且默认折叠",
    );
    check(
      reflectionInfo.historyText.includes("版本 v1") &&
        reflectionInfo.historyText.includes("覆盖区间 1–5"),
      "历史行摘要含版本与覆盖区间",
    );
    await page.locator('[data-testid="reflection-history-toggle"]').first().click();
    await page.waitForSelector('[data-testid="reflection-history-body"]', { timeout: 5000 });
    const historyBodyText = (
      await page.locator('[data-testid="reflection-history-body"]').innerText()
    ).trim();
    console.log(`展开历史 v1：${historyBodyText.replace(/\s+/g, " ").slice(0, 90)}`);
    check(
      historyBodyText.includes("第一版画像内容") &&
        historyBodyText.includes("第一版第二行") &&
        historyBodyText.includes("stale_reason：—"),
      "展开历史 v1 可见完整 content 与 stale_reason",
    );
  } finally {
    if (seed !== null) {
      try {
        const residue = cleanupSessions([seed.session_id]);
        const clean = Object.values(residue).every((value) => value === 0);
        check(clean, `清理后 sessions/turns/chunks/facts/jobs 残留均为 0：${JSON.stringify(residue)}`);
      } catch (error) {
        check(false, `清理记忆视图探针数据失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    if (page !== null) {
      check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
      if (consoleErrors.length > 0) {
        console.log(consoleErrors.join("\n"));
      }
    }
  }
  return checker;
}

async function getPersonaBackend() {
  const response = await fetch(`${BACKEND_TARGET}/api/persona`, {
    signal: AbortSignal.timeout(5000),
  });
  if (!response.ok) {
    throw new Error(`GET /api/persona 失败：HTTP ${response.status}`);
  }
  return response.json();
}

async function putPersonaBackend(persona) {
  const payload = {
    name: persona.name,
    personality: persona.personality,
    style: persona.style,
    relationship: persona.relationship,
    deep_thinking: Boolean(persona.deep_thinking),
  };
  const response = await fetch(`${BACKEND_TARGET}/api/persona`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(5000),
  });
  if (!response.ok) {
    throw new Error(`PUT /api/persona 失败：HTTP ${response.status} ${await response.text()}`);
  }
  return response.json();
}

function samePersona(a, b) {
  return (
    a.name === b.name &&
    a.personality === b.personality &&
    a.style === b.style &&
    a.relationship === b.relationship &&
    Boolean(a.deep_thinking) === Boolean(b.deep_thinking)
  );
}

function seedProbeSummary(sessionId) {
  const script = [
    "import asyncio, json, sys",
    "from app.event_loop import use_selector_event_loop",
    "use_selector_event_loop()",
    "from app.db import close_pool, connection, transaction",
    "async def main():",
    "    session_id = int(sys.argv[1])",
    "    async with connection() as conn, transaction(conn), conn.cursor() as cur:",
    "        await cur.execute(",
    '            "INSERT INTO summaries (session_id, version, range_start, range_end, topic, open_items, tone, stale, stale_reason) "',
    '            "VALUES (%s, 1, 2, 2, %s, %s, %s, false, NULL)",',
    '            (session_id, "探针摘要", "无", "平静"),',
    "        )",
    "    await close_pool()",
    '    print(json.dumps({"ok": True}))',
    "asyncio.run(main())",
  ].join("\n");
  const result = spawnSync("uv", ["run", "python", "-c", script, String(sessionId)], {
    cwd: BACKEND_DIR,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    encoding: "utf-8",
  });
  if (result.status !== 0) {
    throw new Error(`预置探针摘要失败：${result.stderr || result.stdout}`);
  }
}

async function probeEvents({ browser }) {
  const checker = makeChecker();
  const { check } = checker;
  const originalPersona = await getPersonaBackend();
  const newPersona = {
    name: "小忆探针",
    personality: "温和、耐心、爱记笔记",
    style: "简洁、口语化",
    relationship: "测试伙伴",
    deep_thinking: false,
  };
  let personaTouched = false;
  let sessionId = null;
  let page = null;
  let consoleErrors = [];

  try {
    const opened = await openPage(browser);
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    await page.goto(FRONTEND_URL, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="events-status"]', { timeout: 15000 });
    await waitForPage(
      page,
      () =>
        (document.querySelector('[data-testid="events-status"]')?.textContent || "").trim() ===
        "实时连接",
      15000,
      "事件流 ready 后显示实时连接",
    );
    check(true, "记忆事件 SSE 握手后活动条显示「实时连接」");

    await page.click('[data-testid="tab-persona"]');
    await page.waitForSelector('[data-testid="persona-name"]', { timeout: 15000 });
    await waitForPage(
      page,
      (name) => (document.querySelector('[data-testid="persona-name"]')?.value ?? "") === name,
      15000,
      "人设表单加载原值",
      originalPersona.name,
    );
    await page.fill('[data-testid="persona-name"]', newPersona.name);
    await page.fill('[data-testid="persona-personality"]', newPersona.personality);
    await page.fill('[data-testid="persona-style"]', newPersona.style);
    await page.fill('[data-testid="persona-relationship"]', newPersona.relationship);
    const personaToggle = page.locator('[data-testid="persona-deep-thinking"]');
    if (await personaToggle.isChecked()) {
      await personaToggle.uncheck();
    }
    personaTouched = true;
    await page.click('[data-testid="persona-save"]');
    await page.waitForSelector('[data-testid="persona-success"]', { timeout: 10000 });
    const successText = (await page.locator('[data-testid="persona-success"]').innerText()).trim();
    console.log(`人设保存提示：${successText}`);
    check(successText === "已保存，立即生效", "保存后 UI 提示「已保存，立即生效」");

    const savedPersona = await getPersonaBackend();
    console.log(
      `人设保存前后 GET：before=${JSON.stringify(originalPersona)} after=${JSON.stringify(savedPersona)}`,
    );
    check(samePersona(savedPersona, newPersona), "GET /api/persona 五项与保存内容一致");
    const chatToggleChecked = await page.locator('[data-testid="thinking-toggle"]').isChecked();
    check(!chatToggleChecked, "保存 persona 后聊天页深度思考开关同步为关");

    await page.click('[data-testid="tab-profile"]');
    await page.waitForSelector('[data-testid="profile-tab"]', { timeout: 15000 });
    const baselineIds = await fetch(`${BACKEND_TARGET}/api/sessions`, {
      signal: AbortSignal.timeout(3000),
    })
      .then((response) => response.json())
      .then((body) => (body.items ?? []).map((item) => item.id))
      .catch(() => []);
    const baselineFactIds = await fetch(`${BACKEND_TARGET}/api/memory/profile?status=active`, {
      signal: AbortSignal.timeout(3000),
    })
      .then((response) => response.json())
      .then((body) => (body.items ?? []).map((item) => item.id))
      .catch(() => []);
    await page.fill('[data-testid="chat-input"]', "记住我喜欢喝乌龙茶。");
    await page.press('[data-testid="chat-input"]', "Enter");
    const createdId = await waitForNewSessionId(baselineIds, 15000);
    if (createdId === null) {
      throw new Error("未能捕获新建会话 id，无法保证后续清理");
    }
    sessionId = createdId;
    await waitForPage(
      page,
      () => {
        const turns = [...document.querySelectorAll('[data-testid="chat-turn"]')];
        const last = turns[turns.length - 1];
        const input = document.querySelector('[data-testid="chat-input"]');
        return !!last?.querySelector('[data-testid="elapsed"]') && !!input && !input.disabled;
      },
      90000,
      "短消息流式完成",
    );
    const lastTurn = page.locator('[data-testid="chat-turn"]').last();
    const assistantText = (
      await lastTurn.locator('[data-testid="assistant-bubble"]').innerText()
    ).trim();
    console.log(`聊天回复（思考关）：${assistantText.slice(0, 50)}`);
    const reasoningBlocks = await lastTurn.locator('[data-testid="reasoning-block"]').count();
    check(reasoningBlocks === 0, "人设保存后聊天默认思考关（无思考块）");

    const lastTurnData = await fetch(`${BACKEND_TARGET}/api/debug/last-turn`, {
      signal: AbortSignal.timeout(5000),
    }).then((response) => response.json());
    const systemContent = String(lastTurnData.messages?.[0]?.content ?? "");
    const hasPersona = [
      newPersona.name,
      newPersona.personality,
      newPersona.style,
      newPersona.relationship,
    ].every((text) => systemContent.includes(text));
    console.log(
      `last-turn 快照：deep_thinking=${lastTurnData.deep_thinking} system 含新人设=${hasPersona}`,
    );
    check(lastTurnData.deep_thinking === false, "last-turn 快照 deep_thinking=false");
    check(hasPersona, "last-turn system 含新人设名字/性格/风格/关系");

    await waitForPage(
      page,
      (knownIds) => {
        const line = document.querySelector('[data-testid="memory-event-line"]');
        const cards = [
          ...document.querySelectorAll('[data-testid="fact-card"][data-status="active"]'),
        ];
        return (
          !!line &&
          cards.some(
            (card) =>
              !knownIds.includes(Number(card.getAttribute("data-fact-id"))) &&
              (card.textContent || "").includes("茶"),
          )
        );
      },
      120000,
      "活动条出现事件行且档案自动刷新出含茶事实",
      baselineFactIds,
    );
    const eventLineText = (await page.locator('[data-testid="memory-event-line"]').innerText()).trim();
    console.log(`活动条首次事件文本：${eventLineText}`);
    check(
      /^第 \d+ 轮记忆已更新：新增 \d+ · 更新 \d+ · 撤回 \d+$/.test(eventLineText),
      "活动条首次事件行含新增/更新/撤回计数",
    );
    const addedMatch = eventLineText.match(/新增 (\d+)/);
    check(
      !!addedMatch && Number(addedMatch[1]) >= 1,
      `首条 memory_updated 新增计数 ≥ 1（实际 ${addedMatch?.[1] ?? "无"}）`,
    );

    const teaFactId = await page.evaluate((knownIds) => {
      const cards = [
        ...document.querySelectorAll('[data-testid="fact-card"][data-status="active"]'),
      ];
      const card = cards.find(
        (item) =>
          !knownIds.includes(Number(item.getAttribute("data-fact-id"))) &&
          (item.textContent || "").includes("茶"),
      );
      return card ? Number(card.getAttribute("data-fact-id")) : null;
    }, baselineFactIds);
    check(teaFactId !== null, "用户档案 Tab 无需手动刷新即出现新增的含「茶」事实");
    const teaCard = page.locator(`[data-testid="fact-card"][data-fact-id="${teaFactId}"]`);

    seedProbeSummary(sessionId);
    await teaCard.locator('[data-testid="delete-button"]').click();
    await teaCard.locator('[data-testid="confirm-delete"]').waitFor({ state: "visible", timeout: 5000 });
    await teaCard.locator('[data-testid="confirm-delete"]').click();
    await waitForPage(
      page,
      (factId) => {
        const line = document.querySelector('[data-testid="memory-event-line"]');
        const text = (line?.textContent || "").trim();
        const card = document.querySelector(
          `[data-testid="fact-card"][data-fact-id="${factId}"]`,
        );
        return (
          text.includes("撤回 1") &&
          text.includes("摘要 v1") &&
          !!card &&
          card.getAttribute("data-status") === "retracted" &&
          card.classList.contains("fact-card-inactive")
        );
      },
      20000,
      "撤回事件行与灰显卡片",
      teaFactId,
    );
    const deleteLine = (await page.locator('[data-testid="memory-event-line"]').innerText()).trim();
    console.log(`删除事件行：${deleteLine}`);
    check(
      /^第 \d+ 轮记忆已更新：新增 0 · 更新 0 · 撤回 1 · 摘要 v1$/.test(deleteLine),
      "撤回事件行含撤回 1 与摘要 v1",
    );
    const retractedInactive = await page.evaluate((factId) => {
      const card = document.querySelector(`[data-testid="fact-card"][data-fact-id="${factId}"]`);
      return (
        !!card &&
        card.getAttribute("data-status") === "retracted" &&
        card.classList.contains("fact-card-inactive")
      );
    }, teaFactId);
    check(retractedInactive, "撤回后该含「茶」事实卡片灰显");
  } finally {
    if (personaTouched) {
      try {
        await putPersonaBackend(originalPersona);
        const restored = await getPersonaBackend();
        console.log(`恢复后人设 GET：${JSON.stringify(restored)}`);
        check(samePersona(restored, originalPersona), "恢复原人设并复查 GET 一致");
      } catch (error) {
        check(false, `恢复人设失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    if (sessionId !== null) {
      try {
        const residue = cleanupSessions([sessionId]);
        const clean = Object.values(residue).every((value) => value === 0);
        check(clean, `清理后 sessions/turns/chunks/facts/jobs 残留均为 0：${JSON.stringify(residue)}`);
      } catch (error) {
        check(false, `清理事件探针数据失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
    if (page !== null) {
      check(consoleErrors.length === 0, `console error 数为 0（实际：${consoleErrors.length}）`);
      if (consoleErrors.length > 0) {
        console.log(consoleErrors.join("\n"));
      }
    }
  }
  return checker;
}

async function main() {
  const args = process.argv.slice(2);
  const probeIndex = args.indexOf("--probe");
  const probeName = probeIndex >= 0 ? args[probeIndex + 1] : "";
  const probes = {
    skeleton: probeSkeleton,
    chat: probeChat,
    profile: probeProfile,
    search: probeSearch,
    memory: probeMemory,
    events: probeEvents,
  };
  if (!probeName || !Object.hasOwn(probes, probeName)) {
    console.error(`用法：node scripts/smoke.mjs --probe <${Object.keys(probes).join("|")}>`);
    process.exitCode = 1;
    return;
  }

  const children = [];
  let browser = null;
  let exitCode = 0;
  try {
    await ensureBackend(children);
    await ensureFrontend(children);
    const browserPath = findBrowserPath();
    console.log(`浏览器：${browserPath}`);
    browser = await chromium.launch({ executablePath: browserPath, headless: true });
    const result = await probes[probeName]({ browser });
    const failures = result?.failures ?? [];
    if (failures.length > 0) {
      console.log(`\n${probeName} 探针失败：${failures.length} 项`);
      exitCode = 1;
    } else {
      console.log(`\n${probeName} 探针全部通过`);
    }
  } catch (error) {
    console.error(`FAIL ${error instanceof Error ? error.message : String(error)}`);
    exitCode = 1;
  } finally {
    for (const child of children) {
      stopChild(child);
    }
    if (browser) {
      await Promise.race([browser.close().catch(() => {}), sleep(5000)]);
    }
  }
  if (exitCode !== 0) {
    process.exitCode = exitCode;
  }
}

await main();
