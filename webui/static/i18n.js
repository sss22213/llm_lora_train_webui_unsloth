"use strict";

// 介面多國語言。繁體中文原文就是 key：程式裡寫 t("原文 {name}", { name })，
// 其他語言的對照表在 i18n/<語言>.json；查不到就顯示原文，不會讓畫面空白。
// - ui：index.html 的文字與 app.js 的字串
// - server：後端回傳的訊息（錯誤、任務失敗原因、版本操作結果），由 tServer 比對
const LANGUAGES = {
  "zh-TW": { name: "繁體中文", html: "zh-Hant" },
  en: { name: "English", html: "en" },
  ja: { name: "日本語", html: "ja" },
  ko: { name: "한국어", html: "ko" },
  "zh-CN": { name: "简体中文", html: "zh-Hans" },
};
const SOURCE_LANGUAGE = "zh-TW";
const LANGUAGE_STORAGE_KEY = "lora-forge-language";
const TRANSLATABLE = /[　-〿一-鿿＀-￯]/;

const i18n = {
  language: SOURCE_LANGUAGE,
  ui: {},
  serverExact: {},
  serverPatterns: [],
  staticText: null, // index.html 原本的文字節點與屬性，切換語言時從原文重新翻譯
  bound: new Map(), // setText 設過的元素，切換語言時重新套用
  request: 0,
};

function fillPlaceholders(template, params) {
  return template.replace(/\{(\w+)\}/g, (match, name) => (params && name in params ? String(params[name]) : match));
}

function t(source, params) {
  return fillPlaceholders(i18n.ui[source] ?? source, params);
}

function formatNumber(value) {
  return Number(value).toLocaleString(i18n.language);
}

// 後端訊息以「訓練程序結束碼：{code}」這種樣板比對；抓到的部分本身也可能是
// 另一則後端訊息（例如「更新未啟用；…：<原因>」），所以遞迴翻譯。
function tServer(message) {
  if (!message || !TRANSLATABLE.test(message)) return message;
  const exact = i18n.serverExact[message];
  if (exact !== undefined) return exact;
  for (const { pattern, names, target } of i18n.serverPatterns) {
    const match = pattern.exec(message);
    if (match) return fillPlaceholders(target, Object.fromEntries(names.map((name, index) => [name, tServer(match[index + 1])])));
  }
  return message;
}

function compileServerMessages(messages) {
  i18n.serverExact = {};
  i18n.serverPatterns = [];
  Object.entries(messages).forEach(([source, target]) => {
    const names = [...source.matchAll(/\{(\w+)\}/g)].map((match) => match[1]);
    if (!names.length) {
      i18n.serverExact[source] = target;
      return;
    }
    const literals = source.split(/\{\w+\}/);
    const body = literals.map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("([\\s\\S]*?)");
    i18n.serverPatterns.push({ pattern: new RegExp(`^${body}$`), names, target, weight: literals.join("").length });
  });
  i18n.serverPatterns.sort((a, b) => b.weight - a.weight); // 固定文字較多的樣板先比對
}

function collectStaticText() {
  const entries = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.parentElement.closest("script, [data-no-i18n]") || !TRANSLATABLE.test(node.nodeValue)) continue;
    const [, lead, source, trail] = /^(\s*)([\s\S]*?)(\s*)$/.exec(node.nodeValue);
    entries.push({ element: node, apply: () => { node.nodeValue = lead + t(source) + trail; } });
  }
  document.querySelectorAll("[placeholder], [aria-label], [title]").forEach((element) => {
    ["placeholder", "aria-label", "title"].forEach((name) => {
      const source = element.getAttribute(name);
      if (source && TRANSLATABLE.test(source)) entries.push({ element, apply: () => element.setAttribute(name, t(source)) });
    });
  });
  return entries;
}

// 給程式會改寫、但平常不會重新 render 的元素用（按鈕、連線狀態）
function setText(selector, render) {
  i18n.bound.set(selector, render);
  document.querySelector(selector).textContent = render();
}

function matchLanguage(tag) {
  const value = String(tag || "").toLowerCase();
  if (/^zh\b/.test(value)) return /hans|-cn|-sg|-my/.test(value) ? "zh-CN" : "zh-TW";
  return Object.keys(LANGUAGES).find((code) => value === code || value.startsWith(`${code}-`)) || null;
}

function preferredLanguage() {
  let saved = null;
  try { saved = localStorage.getItem(LANGUAGE_STORAGE_KEY); } catch (_) { /* 瀏覽器停用儲存空間 */ }
  if (saved && Object.hasOwn(LANGUAGES, saved)) return saved;
  for (const tag of navigator.languages || [navigator.language]) {
    const match = matchLanguage(tag);
    if (match) return match;
  }
  return "en";
}

// 回傳 true 表示已切換；讀取期間又選了別的語言時，較早的那次直接作廢
async function loadLanguage(language, remember = false) {
  const request = ++i18n.request;
  let messages = { ui: {}, server: {} };
  if (language !== SOURCE_LANGUAGE) {
    const response = await fetch(`/static/i18n/${language}.json`);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    messages = await response.json();
  }
  if (request !== i18n.request) return false;
  i18n.staticText ??= collectStaticText();
  i18n.language = language;
  i18n.ui = messages.ui;
  compileServerMessages(messages.server);
  document.documentElement.lang = LANGUAGES[language].html;
  i18n.staticText = i18n.staticText.filter((entry) => entry.element.isConnected); // 已被程式改寫的不再處理
  i18n.staticText.forEach((entry) => entry.apply());
  i18n.bound.forEach((render, selector) => { document.querySelector(selector).textContent = render(); });
  if (remember) {
    try { localStorage.setItem(LANGUAGE_STORAGE_KEY, language); } catch (_) { /* 只影響下次開啟 */ }
  }
  return true;
}
