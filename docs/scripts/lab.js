/* Live bench controller: calls the library compiled to JavaScript in
   docs/engine/moonwnpu.js. No model logic lives here; the page only renders
   the JSON that run_lab returns. */
(() => {
  const rootEl = document.documentElement;
  const CLAUSES = {
    mlp: [
      "The reference context records a four-node MLP graph, reports its descriptor, runs the dispatch and exposes the missing GPU attachment on export.",
      "参考上下文记录四节点 MLP 图，输出图描述符，执行 dispatch，并在导出时暴露尚未绑定 GPU 设备的事实。",
    ],
    binding: [
      "Context options resolve precedence, tensor flags are enforced, and both the navigator probe and the export path report their real refusals.",
      "上下文选项按优先级归并，张量标志被逐项校验，navigator 探测与导出路径都返回真实的拒绝信息。",
    ],
    fallback: [
      "The same moonggml graph runs with WnpuBackend offloading the supported prefix and, with an unavailable driver, falls back entirely to the CPU backend with identical outputs.",
      "同一个 moonggml 图在 WnpuBackend 下卸载受支持的前段；驱动不可用时整图回落到 CPU 后端，输出保持一致。",
    ],
    refusal: [
      "Malformed descriptors, constant lengths and tensor writes are refused before any driver dispatch, each naming the values either side of the rule.",
      "畸形描述符、常量长度与张量写入会在触达驱动前被拒绝，每条信息都给出规则两侧的实测值。",
    ],
  };

  let enginePromise = null;
  const loadEngine = () => {
    if (!enginePromise) {
      enginePromise = import(new URL("../engine/moonwnpu.js", import.meta.url).href);
    }
    return enginePromise;
  };

  function writeOut(el, text) {
    if (!el) return;
    const lines = String(text).split("\n");
    el.textContent = "";
    lines.forEach((line, i) => {
      const span = document.createElement("span");
      span.className = "out-line";
      span.style.animationDelay = `${Math.min(i * 14, 260)}ms`;
      span.textContent = line === "" ? "\u00a0" : line;
      el.appendChild(span);
      el.appendChild(document.createTextNode("\n"));
    });
  }

  function currentLang() {
    return rootEl.dataset.lang === "zh" ? 1 : 0;
  }

  document.addEventListener("DOMContentLoaded", () => {
    const params = new URLSearchParams(location.search);
    const cases = ["mlp", "binding", "fallback", "refusal"];
    const fromUrl = params.get("case");

    document.querySelectorAll(".lab-root").forEach((root) => {
      const role = (name) => root.querySelector(`[data-role="${name}"]`);
      const descriptorEl = role("descriptor");
      const bindingEl = role("binding");
      const traceEl = role("trace");
      const stampEl = role("stamp");
      const clauseEl = role("clause");
      const gauges = [...document.querySelectorAll("[data-gauge]")];
      const buttons = [...root.querySelectorAll("[data-case]")];
      const presets = [...document.querySelectorAll("[data-preset]")];

      let scenario = fromUrl && cases.includes(fromUrl) ? fromUrl : (root.dataset.defaultCase || "mlp");
      let engine = null;
      let pending = 0;

      const values = () => {
        const out = { x0: 1.0, x1: 1.0 };
        gauges.forEach((g) => {
          const v = Number(g.value);
          out[g.dataset.gauge] = Number.isFinite(v) ? v : 0.0;
        });
        if (params.get("x0") !== null && gauges.length === 0) out.x0 = Number(params.get("x0")) || 0.0;
        if (params.get("x1") !== null && gauges.length === 0) out.x1 = Number(params.get("x1")) || 0.0;
        return out;
      };

      const syncOutputs = () => {
        const v = values();
        document.querySelectorAll("[data-out]").forEach((el) => {
          const val = v[el.dataset.out];
          if (typeof val === "number") el.textContent = val.toFixed(2);
        });
      };

      const setClause = () => {
        if (!clauseEl) return;
        const text = CLAUSES[scenario] ? CLAUSES[scenario][currentLang()] : "";
        clauseEl.textContent = text;
      };

      const setPressed = () => {
        buttons.forEach((b) => {
          b.setAttribute("aria-pressed", b.dataset.case === scenario ? "true" : "false");
        });
      };

      const run = async () => {
        setPressed();
        syncOutputs();
        setClause();
        const { x0, x1 } = values();
        if (!engine) {
          try {
            engine = await loadEngine();
          } catch (_) {
            if (descriptorEl) writeOut(descriptorEl, "docs/engine/moonwnpu.js is built by the Docs workflow.");
            if (bindingEl) writeOut(bindingEl, "Local preview: run `moon build --target js --release src/examples/browser`");
            if (traceEl) writeOut(traceEl, "and copy browser.js to docs/engine/moonwnpu.js to run the live library.");
            if (stampEl) {
              stampEl.textContent = "Engine not built";
              stampEl.hidden = false;
            }
            return;
          }
        }
        const ticket = ++pending;
        try {
          const res = JSON.parse(engine.run_lab(scenario, x0, x1));
          if (ticket !== pending) return;
          if (descriptorEl) writeOut(descriptorEl, res.descriptor);
          if (bindingEl) writeOut(bindingEl, res.binding);
          if (traceEl) {
            traceEl.classList.toggle("is-refused", !res.ok);
            writeOut(traceEl, res.trace);
          }
          if (stampEl) {
            stampEl.hidden = false;
            stampEl.textContent = res.stamp || (res.ok ? "Executed" : "Refused");
            stampEl.classList.toggle("stamp--ok", Boolean(res.ok));
          }
          root.dataset.lastTitle = res.title || "";
          const titleEl = role("title");
          if (titleEl && res.title) titleEl.textContent = res.title;
        } catch (err) {
          if (traceEl) writeOut(traceEl, `run_lab failed: ${err && err.message ? err.message : err}`);
        }
      };

      buttons.forEach((b) => {
        b.addEventListener("click", () => {
          scenario = b.dataset.case;
          run();
        });
      });

      gauges.forEach((g) => {
        g.addEventListener("input", () => {
          syncOutputs();
          requestAnimationFrame(run);
        });
      });

      presets.forEach((p) => {
        p.addEventListener("click", () => {
          gauges.forEach((g) => {
            const key = g.dataset.gauge;
            if (p.dataset[key] !== undefined) g.value = p.dataset[key];
          });
          run();
        });
      });

      document.addEventListener("langchange", () => {
        setClause();
      });

      run();
    });
  });
})();
