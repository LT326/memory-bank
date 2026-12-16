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
      console.log(`后端已就绪：${BACKEND_TARGET}`);
      return { spawned: true, logs };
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

async function main() {
  const args = process.argv.slice(2);
  const probeIndex = args.indexOf("--probe");
  const probeName = probeIndex >= 0 ? args[probeIndex + 1] : "";
  const probes = { skeleton: probeSkeleton };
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
