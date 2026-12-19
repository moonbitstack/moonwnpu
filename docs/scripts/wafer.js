/* Site behaviour: silicon material themes, two languages, the reading rail,
   the reference filter and the bench guards. Degrades to a readable static
   page when scripting is off. */
(() => {
  const THEME_KEY = "moonwnpu_theme_mode";
  const TZ_KEY = "moonwnpu_tz";
  const LANG_KEY = "moonwnpu_lang";
  const root = document.documentElement;

  root.classList.add("js");

  const params = new URLSearchParams(location.search);

  /* ---------- material ---------- */

  const defaultTz = () => {
    try {
      return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
    } catch (_) {
      return "UTC";
    }
  };

  const tzNow = (tz) => {
    try {
      const parts = new Intl.DateTimeFormat("en-GB", {
        hour: "numeric",
        hour12: false,
        timeZone: tz,
      }).formatToParts(new Date());
      const h = parts.find((p) => p.type === "hour");
      return h ? Number(h.value) % 24 : new Date().getHours();
    } catch (_) {
      return new Date().getHours();
    }
  };

  const resolve = (mode, tz) => {
    if (mode === "light" || mode === "dark") return mode;
    if (mode === "scheduled") {
      const h = tzNow(tz || defaultTz());
      return h >= 7 && h < 19 ? "light" : "dark";
    }
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  };

  const THEME_WORDS = {
    system: ["Auto", "随系统"],
    light: ["Porcelain", "冰青瓷"],
    dark: ["Obsidian", "黑曜硅"],
    scheduled: ["Timed", "按时"],
  };

  const applyTheme = (mode, persist) => {
    const tz = sessionStorage.getItem(TZ_KEY) || defaultTz();
    if (persist) sessionStorage.setItem(THEME_KEY, mode);
    root.dataset.themeMode = mode;
    root.dataset.resolvedTheme = resolve(mode, tz);
    document.querySelectorAll("[data-theme-opt]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.themeOpt === mode));
    });
    const label = document.getElementById("q-theme-label");
    if (label) {
      const word = THEME_WORDS[mode] || THEME_WORDS.system;
      label.textContent = root.dataset.lang === "zh" ? word[1] : word[0];
    }
  };

  /* ---------- language ---------- */

  const detectLang = () => {
    const saved = sessionStorage.getItem(LANG_KEY);
    if (saved === "zh" || saved === "en") return saved;
    const first = String((navigator.languages && navigator.languages[0]) || navigator.language || "").toLowerCase();
    if (first.startsWith("zh")) return "zh";
    return "en";
  };

  const applyLang = (lang, persist) => {
    if (persist) sessionStorage.setItem(LANG_KEY, lang);
    root.dataset.lang = lang;
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-en][data-zh]").forEach((el) => {
      const next = lang === "zh" ? el.dataset.zh : el.dataset.en;
      if (el.innerHTML !== next) el.innerHTML = next;
    });
    document.querySelectorAll("[data-placeholder-en][data-placeholder-zh]").forEach((el) => {
      el.setAttribute("placeholder", lang === "zh" ? el.dataset.placeholderZh : el.dataset.placeholderEn);
    });
    const btn = document.getElementById("lang-toggle");
    if (btn) btn.textContent = lang === "zh" ? "EN" : "中文";
    applyTheme(root.dataset.themeMode || "system", false);
    document.dispatchEvent(new CustomEvent("langchange", { detail: { lang } }));
  };

  const initMode = params.get("theme") || sessionStorage.getItem(THEME_KEY) || "system";
  const initLang = params.get("lang") || detectLang();
  root.dataset.themeMode = initMode;
  root.dataset.resolvedTheme = resolve(initMode, sessionStorage.getItem(TZ_KEY) || defaultTz());
  root.dataset.lang = initLang;
  root.lang = initLang === "zh" ? "zh-CN" : "en";

  /* ---------- scroll gauge ---------- */

  let raf = 0;
  const markScroll = () => {
    raf = 0;
    root.classList.toggle("at-top", scrollY <= 0);
  };
  addEventListener("scroll", () => {
    if (!raf) raf = requestAnimationFrame(markScroll);
  }, { passive: true });
  markScroll();

  /* ---------- controls ---------- */

  const wireControls = () => {
    const tz = document.getElementById("q-tz");
    if (tz) {
      const current = sessionStorage.getItem(TZ_KEY) || defaultTz();
      const zones = [current, "UTC", "Asia/Shanghai", "Asia/Tokyo", "Asia/Kolkata", "Europe/London", "America/New_York"]
        .filter((v, i, a) => v && a.indexOf(v) === i);
      tz.innerHTML = zones.map((z) => `<option value="${z}">${z}</option>`).join("");
      tz.value = current;
      tz.addEventListener("change", () => {
        sessionStorage.setItem(TZ_KEY, tz.value);
        applyTheme(root.dataset.themeMode || "system", false);
      });
    }

    const trigger = document.getElementById("q-theme-trigger");
    const drawer = document.getElementById("quarry-menu");
    if (trigger && drawer) {
      const close = () => {
        drawer.classList.remove("is-open");
        trigger.setAttribute("aria-expanded", "false");
      };
      trigger.addEventListener("click", (e) => {
        e.stopPropagation();
        const open = drawer.classList.toggle("is-open");
        trigger.setAttribute("aria-expanded", String(open));
      });
      document.addEventListener("click", (e) => {
        if (!drawer.contains(e.target) && e.target !== trigger) close();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") close();
      });
    }

    document.querySelectorAll("[data-theme-opt]").forEach((b) => {
      b.addEventListener("click", () => applyTheme(b.dataset.themeOpt, true));
    });

    const langBtn = document.getElementById("lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", () => applyLang(root.dataset.lang === "zh" ? "en" : "zh", true));
    }

    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if ((root.dataset.themeMode || "system") === "system") applyTheme("system", false);
    });

    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const source = document.querySelector(btn.dataset.copy);
        if (!source) return;
        try {
          await navigator.clipboard.writeText(source.textContent.trim());
        } catch (_) {
          return;
        }
        const old = btn.textContent;
        btn.textContent = root.dataset.lang === "zh" ? "已复制" : "Copied";
        setTimeout(() => { btn.textContent = old; }, 1400);
      });
    });

    applyLang(initLang, false);
    applyTheme(initMode, false);
  };

  /* ---------- guide: the rail follows the reading ---------- */

  const wireRail = () => {
    const links = [...document.querySelectorAll(".rail a[href^='#']")];
    const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    if (!targets.length) return;
    const set = () => {
      links.forEach((a) => a.classList.remove("is-active"));
      const y = scrollY + innerHeight * 0.32;
      let current = targets[0];
      targets.forEach((t) => {
        if (t.offsetTop <= y) current = t;
      });
      const link = links.find((a) => a.getAttribute("href") === `#${current.id}`);
      if (link) link.classList.add("is-active");
      targets.forEach((t) => t.classList.remove("is-active"));
      current.classList.add("is-active");
    };
    addEventListener("scroll", set, { passive: true });
    set();
  };

  /* ---------- api: the filter slot ---------- */

  const wireFilter = () => {
    const input = document.getElementById("quarry-search");
    if (!input) return;
    const count = document.querySelector(".slot-search .count");
    const rows = [...document.querySelectorAll(".decl")];
    const groups = [...document.querySelectorAll(".pkg")];
    let empty = document.querySelector(".empty");
    if (!empty) {
      empty = document.createElement("p");
      empty.className = "empty";
      empty.hidden = true;
      empty.dataset.en = "No such etch on this wafer";
      empty.dataset.zh = "晶圆上无此蚀刻";
      input.closest(".docgrid").querySelector(".stack, .docbody")?.appendChild(empty);
    }
    const run = () => {
      const q = input.value.trim().toLowerCase();
      let shown = 0;
      rows.forEach((row) => {
        const hit = !q || row.textContent.toLowerCase().includes(q);
        row.hidden = !hit;
        if (hit) shown += 1;
      });
      groups.forEach((g) => {
        const any = [...g.querySelectorAll(".decl")].some((r) => !r.hidden);
        g.hidden = !any;
      });
      if (count) count.textContent = `${shown} / ${rows.length}`;
      empty.hidden = shown > 0;
      empty.textContent = root.dataset.lang === "zh" ? empty.dataset.zh : empty.dataset.en;
    };
    input.addEventListener("input", run);
    document.addEventListener("langchange", run);
    run();
  };

  /* ---------- light follows the pointer over the die ---------- */

  const wireParallax = () => {
    const fig = document.querySelector(".sculpt svg");
    if (!fig || matchMedia("(prefers-reduced-motion: reduce)").matches || matchMedia("(pointer: coarse)").matches) return;
    let tx = 0, ty = 0, cx = 0, cy = 0, live = false;
    const frame = () => {
      cx += (tx - cx) * 0.08;
      cy += (ty - cy) * 0.08;
      fig.style.transform = `translate3d(${cx.toFixed(2)}px, ${cy.toFixed(2)}px, 0) rotate(${(cx * 0.04).toFixed(3)}deg)`;
      if (Math.abs(tx - cx) > 0.05 || Math.abs(ty - cy) > 0.05) {
        requestAnimationFrame(frame);
      } else {
        live = false;
      }
    };
    addEventListener("pointermove", (e) => {
      const nx = (e.clientX / innerWidth - 0.5) * 2;
      const ny = (e.clientY / innerHeight - 0.5) * 2;
      tx = nx * -7;
      ty = ny * -5;
      if (!live) {
        live = true;
        requestAnimationFrame(frame);
      }
    }, { passive: true });
  };

  /* ---------- guards: no ghost drags, no page-wide selection ---------- */

  const wireGuards = () => {
    document.addEventListener("dragstart", (e) => {
      if (!(e.target && e.target.closest && e.target.closest("[draggable='true']"))) e.preventDefault();
    });
    document.addEventListener("keydown", (e) => {
      const all = (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && String(e.key).toLowerCase() === "a";
      if (!all) return;
      const t = e.target;
      const typing = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable);
      if (typing) return;
      const sel = window.getSelection && window.getSelection();
      const anchor = sel && sel.anchorNode
        ? (sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement)
        : null;
      const box = anchor && anchor.closest ? anchor.closest("pre") : null;
      if (box && sel && !sel.isCollapsed) {
        e.preventDefault();
        const range = document.createRange();
        range.selectNodeContents(box);
        sel.removeAllRanges();
        sel.addRange(range);
        return;
      }
      e.preventDefault();
    });
  };

  /* ---------- the etched mark ----------
     One visit in five the W/N ligature carries a dashed refractive channel.
     The roll is kept in sessionStorage so a reader sees the same mark across
     the whole visit and never has it change underfoot. */
  const MARK_KEY = "moonwnpu_mark";
  const ETCHED_MARK = "./assets/logo-etched.svg";

  const dressMark = () => {
    let roll;
    try {
      roll = sessionStorage.getItem(MARK_KEY);
      if (roll === null) {
        roll = Math.random() < 0.2 ? "etched" : "plain";
        sessionStorage.setItem(MARK_KEY, roll);
      }
    } catch (_) {
      roll = Math.random() < 0.2 ? "etched" : "plain";
    }
    if (roll !== "etched") return;
    document.querySelectorAll('img[src$="assets/logo.svg"]').forEach((img) => {
      img.src = ETCHED_MARK;
      if (img.alt) img.alt = "moonwnpu: the W/N ligature with a dashed refractive channel";
    });
  };

  document.addEventListener("DOMContentLoaded", () => {
    dressMark();
    wireControls();
    wireRail();
    wireFilter();
    wireParallax();
    wireGuards();
  });
})();
