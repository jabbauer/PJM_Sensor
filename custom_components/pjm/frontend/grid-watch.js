/* Optional Grid Watch cards. No polling of PJM, no automatic dashboard edits. */
(() => {
  "use strict";
  const fields = {
    grid: "Grid power",
    imports: "Import energy",
    exports: "Export energy",
    solar: "Solar power",
    house: "Household power",
    retail: "Retail price",
    hvac: "HVAC status",
  };
  const esc = (v) =>
    String(v ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const units = {
    W: 0.001,
    kW: 1,
    MW: 1000,
    Wh: 0.001,
    kWh: 1,
    MWh: 1000,
    "$/MWh": 0.1,
    "USD/MWh": 0.1,
    "$/kWh": 100,
    "USD/kWh": 100,
    "¢/kWh": 1,
    "c/kWh": 1,
  };
  const number = (v) =>
    (typeof v === "number" || (typeof v === "string" && v.trim())) &&
    Number.isFinite(+v)
      ? +v
      : null;
  const fmt = (n, d = 2) =>
    number(n) == null
      ? "—"
      : Number(n).toLocaleString(undefined, { maximumFractionDigits: d });
  const unit = (s) => s?.attributes?.unit_of_measurement;
  const usable = (s) => s && !["unavailable", "unknown"].includes(s.state);
  const isMeter = (k) => !["retail", "hvac"].includes(k);
  const compatible = (k, u) =>
    k === "hvac" ||
    (k === "retail"
      ? Object.hasOwn(units, u) && u.includes("/")
      : (["imports", "exports"].includes(k)
          ? ["Wh", "kWh", "MWh"]
          : ["W", "kW", "MW"]
        ).includes(u));
  function errors(c, h) {
    const keys = Object.keys(fields).filter((k) => c[k]);
    if (new Set(keys.map((k) => c[k])).size !== keys.length)
      return "Choose distinct sources.";
    if (Boolean(c.imports) !== Boolean(c.exports))
      return "Choose both energy counters or clear both.";
    for (const k of keys) {
      const s = h.states[c[k]];
      if (!s || (!compatible(k, unit(s)) && usable(s)))
        return fields[k] + " · check access and units";
    }
    return "";
  }
  function reading(k, c, h) {
    const s = h.states[c[k]];
    if (!usable(s) || !compatible(k, unit(s))) return null;
    const n = number(s.state);
    return n == null
      ? null
      : n * units[unit(s)] * (k === "grid" && c.reverse ? -1 : 1);
  }
  const sourceKey = (r) => r.entry + "|" + r.zone;
  function group(rows, c) {
    const choices = new Map(
      rows.map((r) => [sourceKey(r), r.zone + " · " + r.entry.slice(-6)]),
    );
    const selected =
      c.source || (choices.size === 1 ? [...choices.keys()][0] : null);
    const roles = {};
    for (const r of rows)
      if (sourceKey(r) === selected) roles[r.role] = r.entity;
    return { choices, selected, roles };
  }
  const meters = (c) =>
    Object.fromEntries(
      Object.keys(fields)
        .filter((k) => isMeter(k) && c[k])
        .map((k) => [k, c[k]]),
    );
  // Shared day-ahead display. Timestamps, never array indices, identify delivery hours.
  function priceDays(a, zone, selected, now, cents) {
    if (!a?.lmp_day || !Array.isArray(a.hourly_prices))
      return "<small>Day-ahead supply unavailable</small>";
    const local = new Intl.DateTimeFormat("sv-SE", {
      timeZone: zone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    });
    const date = new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      month: "short",
      day: "numeric",
    });
    const hour = new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      hour: "numeric",
      timeZoneName: "short",
    });
    const tick = new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      hour: "numeric",
    });
    const unit = cents ? "¢/kWh" : "$/MWh";
    const price = (v) => (v == null ? "—" : v.toFixed(2));
    const start = Date.parse(a.lmp_day + "T00:00Z");
    if (!Number.isFinite(start))
      return "<small>Delivery date unavailable</small>";
    const rows = new Map();
    for (const r of [...a.hourly_prices, ...(a.tomorrow_hourly_prices || [])])
      if (Number.isFinite(r.price))
        rows.set(Date.parse(r.start_utc), r.price / (cents ? 10 : 1));
    const groups = [0, 1].map((i) => {
      const base = start + i * 86400000,
        key = new Date(base).toISOString().slice(0, 10),
        slots = [];
      for (let j = -14; j < 38; j++) {
        const t = base + j * 3600000;
        if (local.format(t) === key) slots.push({ t, v: rows.get(t) });
      }
      return slots;
    });
    const all = groups.flat(),
      values = all.map((x) => x.v).filter(Number.isFinite);
    if (!values.length) return "<small>No published day-ahead prices</small>";
    const hi = Math.max(0, ...values),
      lo = Math.min(0, ...values),
      range = hi - lo || 1;
    const active =
      all.find((x) => x.t === selected) ||
      all.find((x) => x.t <= now && now < x.t + 3600000) ||
      all[0];
    const label = ({ t, v }) =>
      date.format(t) +
      " · " +
      hour.format(t) +
      " · " +
      (v == null ? "Not published" : price(v) + " " + unit);
    const panels = groups
      .map((slots, n) => {
        const valid = slots.filter((x) => x.v != null);
        const avg = valid.reduce((s, x) => s + x.v, 0) / valid.length;
        const title =
          (a.lmp_day === local.format(now)
            ? (n ? "Tomorrow" : "Today") + " · "
            : "") + date.format(slots[0].t);
        const stats = valid.length
          ? valid.length + "/" + slots.length + " published · Avg " + price(avg)
          : "Awaiting publication";
        return `<section style="--tone:var(--${n ? "violet, #9465cf" : "blue"})"><div class="da-line"><b>${title}</b><small>${stats}</small></div>
      <div class="da-plot"><small style="top:0">${price(hi)}</small><small style="top:50%">${price((hi + lo) / 2)}</small><small style="top:100%">${price(lo)}</small>
      <div class="da-zero" style="bottom:${(-lo / range) * 100}%"></div>
      ${slots
        .map(
          (
            { t, v },
            i,
          ) => `<button type="button" data-outlook="${t}" aria-label="${label({ t, v })}" title="${label({ t, v })}" aria-pressed="${active.t === t}" class="da-hour${v == null ? " gap" : ""}">
      ${v == null ? "" : `<i style="bottom:${((Math.min(0, v) - lo) / range) * 100}%;height:${Math.max(0.8, (Math.abs(v) / range) * 100)}%"></i>`}
      ${i % 4 === 0 && i < slots.length - 1 ? `<span>${tick.format(t).replace(" ", "")}</span>` : ""}</button>`,
        )
        .join("")}</div></section>`;
      })
      .join("");
    return `<div class="da-line"><h3>Day-ahead wholesale · ${unit}</h3><small>Published hours only · Stripes indicate gaps</small></div>
    ${a.lmp_day !== local.format(now) || a.price_stale ? "<small>Last available delivery dates</small>" : ""}
    <div class="da-panels">${panels}</div><div class="da-read" aria-live="polite">${label(active)}</div>`;
  }
  const style = `
.da-line{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline;justify-content:space-between}
.da-panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin:16px 0 28px}
.da-panels b{color:var(--tone)}.da-panels section{min-width:0}
.da-plot{position:relative;display:flex;gap:2px;height:134px;margin:20px 10px 4px 44px;background:linear-gradient(transparent 49.5%,var(--rule,var(--line)) 50%,transparent 50.5%);border-block:1px solid var(--rule,var(--line))}
.da-plot small{position:absolute;right:calc(100% + 6px);transform:translateY(-50%);font-size:11px}
.da-plot .da-zero{position:absolute;width:100%;border-top:1px solid var(--sub,var(--muted))}
.da-panels .da-plot button.da-hour{flex:1;min-width:0;padding:0;border:0;position:relative;background:transparent;border-radius:0}
.da-hour i{position:absolute;left:0;width:100%;background:var(--tone);border-radius:3px}
.da-panels .da-plot button.da-hour.gap{background:repeating-linear-gradient(45deg,transparent,transparent 4px,var(--rule,var(--line)) 4px,var(--rule,var(--line)) 5px)}
.da-hour[aria-pressed=true],.da-hour:hover{outline:2px solid var(--teal,#07977f);outline-offset:0}
.da-hour span{position:absolute;top:calc(100% + 5px);left:-3px;white-space:nowrap;font:11px system-ui}
.da-read{border-radius:9px;background:var(--wash,#08889912);padding:9px 12px;font-weight:600;font-variant-numeric:tabular-nums}
@container(max-width:870px){.da-panels{grid-template-columns:1fr;gap:36px}}

    :host{display:block;color:var(--primary-text-color,#19334a);font:14px/1.45 system-ui;--blue:var(--primary-color,#076ac3);--muted:var(--secondary-text-color,#546d81);--line:var(--divider-color,#dbe4ed)}
    *{box-sizing:border-box}ha-card{display:block;padding:20px;border:1px solid var(--line);border-radius:16px;background:var(--card-background-color,#fff);container-type:inline-size}
    header,article,.pair{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
    h2,h3,p{margin:0}h2{font-size:20px;letter-spacing:-.5px}h3{font-size:15px;margin:18px 0 9px}
    small,.muted{color:var(--muted);font-size:12px}.cap{font-size:11px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:var(--blue)}
    select,button{padding:8px;border:1px solid var(--line);background:transparent;color:inherit;border-radius:8px;max-width:100%;cursor:pointer}button{font-weight:600}
    .metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin:16px 0}
    .metric{padding:12px;border-radius:12px;background:color-mix(in srgb,var(--blue) 6%,transparent);overflow-wrap:anywhere}
    strong{display:block;font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
    .chart{display:flex;align-items:stretch;height:165px;gap:3px;position:relative;margin:12px 0 26px;border-bottom:1px solid var(--line)}
    .bar{position:relative;flex:1;padding:0;border:0;min-width:0}.bar i{position:absolute;left:0;width:100%;border-radius:4px;background:var(--blue)}
    .bar[aria-pressed=true] i{background:#07977f}.bar span{position:absolute;top:100%;margin-top:4px;left:0;font-size:11px}
    .bar.gap{background:repeating-linear-gradient(45deg,transparent,transparent 4px,var(--line) 4px,var(--line) 5px)}
    article{padding:11px 0;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
    article b{font-size:15px}.line{height:5px;background:var(--line);border-radius:3px;margin-top:6px;overflow:hidden}.line div{height:100%;background:#07977f}
    .rank{flex:1;min-width:105px}.notice{color:var(--muted);padding:12px 0}label,ha-selector,#pick select{display:block;width:100%;margin:12px 0}
    @container(max-width:400px){strong{font-size:19px}.metrics{grid-template-columns:repeat(2,1fr)}article{gap:6px}.chart{gap:2px}.metric{padding:10px}}
  `;
  const tile = (label, v, u = "") =>
    `<div class="metric"><small>${esc(label)}</small><strong>${esc(v)} <small>${esc(u)}</small></strong></div>`;
  const notice = (t) => `<p class="notice">${esc(t)}</p>`;
  const call = (h, type, args = {}) => h.callWS({ type, ...args });
  class Base extends HTMLElement {
    constructor() {
      super();
      this.attachShadow({ mode: "open" });
      this.seq = 0;
    }
    setConfig(config) {
      this.c = { ...config };
      this.reset();
    }
    set hass(h) {
      const old = this.h;
      const changed =
        !old ||
        h.connection !== this.h?.connection ||
        h.user?.id !== this.h?.user?.id ||
        h.entities !== this.h?.entities;
      this.h = h;
      if (changed) this.reset();
      else if (this instanceof Editor) {
        for (const picker of this.shadowRoot.querySelectorAll("ha-selector"))
          picker.hass = h;
      } else if (this.c && this.rows) {
        const ids = [
          ...Object.values(this.selection.roles),
          ...Object.keys(fields).map((k) => this.c[k]),
        ].filter(Boolean);
        if (
          ids.some((id) => old?.states[id] !== h.states[id]) ||
          old?.config?.time_zone !== h.config?.time_zone
        )
          this.updateView(this.urgent(old));
      }
    }
    reset() {
      this.rows = null;
      this.years = [];
      this.year = null;
      this.boards = {};
      this.observations = {};
      this.msg = "Loading PJM sources…";
      this.last = null;
      this.index = null;
      const seq = ++this.seq;
      if (!this.h || !this.c) return;
      call(this.h, "pjm/sensors")
        .then((rows) => {
          if (seq !== this.seq) return;
          this.rows = rows;
          this.msg = "";
          this.render();
        })
        .catch(() => {
          if (seq === this.seq) {
            this.msg =
              "PJM discovery unavailable. Check the integration version and entity permissions.";
            this.render();
          }
        });
      this.render();
    }
    get selection() {
      return group(this.rows || [], this.c);
    }
    html(body) {
      this.shadowRoot.innerHTML = `<style>${style}</style><ha-card>${body}</ha-card>`;
    }
  }
  class Editor extends Base {
    change(k, v) {
      const c = { ...this.c };
      if (v) c[k] = v;
      else delete c[k];
      if (k !== "source" && !c.source && this.selection.selected)
        c.source = this.selection.selected;
      this.c = c;
      this.note = "";
      if (!errors(c, this.h))
        this.dispatchEvent(
          new CustomEvent("config-changed", {
            detail: { config: c },
            bubbles: true,
            composed: true,
          }),
        );
      this.render();
    }
    render() {
      if (!this.h || !this.c) return;
      const { choices, selected } = this.selection,
        c = this.c;
      const peaks = c.type === "custom:pjm-system-peaks";
      const history =
        peaks && this.h.config?.components?.includes("grid_watch");
      this
        .html(`<h3>PJM installation and zone</h3><select id="entry"><option value="">Choose a source</option>${[...choices].map(([k, v]) => `<option value="${esc(k)}" ${selected === k ? "selected" : ""}>${esc(v)}</option>`).join("")}</select>
        ${notice(this.msg || errors(c, this.h) || this.note || "Optional sources below are local to this card.")}
        <div id="pick"></div>
        <label><input type="checkbox" id="reverse" ${c.reverse ? "checked" : ""}> Positive grid readings mean export</label>
        <label><input type="checkbox" id="derive" ${c.derive ? "checked" : ""}> Derive load from grid + solar. Same boundary, no other generation or battery flows.</label>
        ${history ? `<label><input type="checkbox" id="history" ${c.history ? "checked" : ""}> Request household readings at tracked peaks</label>` : ""}
        ${history && this.h.user?.is_admin ? '<button id="save">Review shared meter mapping</button>' : ""}
        <p id="review"></p>`);
      const root = this.shadowRoot;
      root.querySelector("#entry").onchange = (e) =>
        this.change("source", e.target.value);
      for (const [key, label] of Object.entries(fields)) {
        if (peaks && key === "retail") continue;
        const hint = document.createElement("small");
        hint.textContent =
          label + (c[key] ? " · " + (unit(this.h.states[c[key]]) || "—") : "");
        root.querySelector("#pick").append(hint);
        if (!customElements.get("ha-selector")) {
          // Some frontend builds lazy-load the selector only in other editors.
          const list = document.createElement("select");
          list.setAttribute("aria-label", label);
          list.add(new Option("None", ""));
          for (const id of Object.keys(this.h.states).sort()) {
            if (
              id === c[key] ||
              (key === "hvac"
                ? /^(climate|sensor|select|binary_sensor)\./.test(id)
                : id.startsWith("sensor.") &&
                  compatible(key, unit(this.h.states[id])))
            )
              list.add(new Option(id, id));
          }
          list.value = c[key] || "";
          list.onchange = () => this.change(key, list.value);
          root.querySelector("#pick").append(list);
          continue;
        }
        const picker = document.createElement("ha-selector");
        picker.hass = this.h;
        picker.selector = {
          entity: key === "hvac" ? {} : { domain: "sensor" },
        };
        picker.value = c[key];
        picker.setAttribute("aria-label", label);
        picker.addEventListener("value-changed", (e) => {
          if (e.detail.value !== this.c[key]) this.change(key, e.detail.value);
        });
        root.querySelector("#pick").append(picker);
      }
      for (const key of ["reverse", "derive", "history"])
        root
          .querySelector("#" + key)
          ?.addEventListener("change", (e) =>
            this.change(key, e.target.checked),
          );
      const save = root.querySelector("#save");
      if (save)
        save.onclick = async () => {
          if (errors(c, this.h)) return;
          const review = root.querySelector("#review");
          try {
            const previous = await call(this.h, "grid_watch/meters");
            review.textContent =
              "Replace shared household inputs with " +
              (Object.values(meters(c)).join(", ") || "no meters") +
              "? Prior summaries are retained.";
            save.textContent = "Confirm shared change";
            save.onclick = async () => {
              save.disabled = true;
              try {
                await call(this.h, "grid_watch/meters", {
                  revision: previous.revision,
                  ids: meters(c),
                  reverse: !!c.reverse,
                });
                review.textContent = "Saved. Refresh cards to reload history.";
              } catch {
                review.textContent =
                  "Check permissions, units and revision. Reopen settings.";
              }
            };
          } catch {
            review.textContent =
              "Install the optional Grid Watch History backend to share meters.";
          }
        };
    }
  }
  // Reconcile only the contents we own. Keep the HA host, focused controls
  // and price bars mounted while updating their values and attributes.
  function reconcile(parent, next) {
    let node = parent.firstChild;
    for (const item of [...next.childNodes]) {
      if (!node) {
        parent.append(item);
        continue;
      }
      const after = node.nextSibling;
      if (node.nodeName !== item.nodeName) node.replaceWith(item);
      else if (node.nodeType === Node.TEXT_NODE) {
        if (node.data !== item.data) node.data = item.data;
      } else if (node.nodeType === Node.ELEMENT_NODE) {
        for (const attr of [...node.attributes])
          if (!item.hasAttribute(attr.name)) node.removeAttribute(attr.name);
        for (const attr of item.attributes)
          if (node.getAttribute(attr.name) !== attr.value)
            node.setAttribute(attr.name, attr.value);
        reconcile(node, item);
      }
      node = after;
    }
    while (node) {
      const after = node.nextSibling;
      node.remove();
      node = after;
    }
  }

  class Card extends Base {
    connectedCallback() {
      this.listeners = new AbortController();
      const options = { passive: true, signal: this.listeners.signal };
      const moving = () => {
        clearTimeout(this.idle);
        this.idle = setTimeout(() => {
          this.idle = null;
          if (this.pending) this.updateView();
        }, 350);
      };
      // Scroll events do not bubble across the companion app's shadow roots.
      for (let el = this; el; el = el.parentNode || el.host)
        el.addEventListener("scroll", moving, options);
      window.addEventListener("scroll", moving, options);
      for (const event of ["touchmove", "touchend", "touchcancel"])
        this.addEventListener(event, moving, options);
      this.observer = new IntersectionObserver((entries, observer) => {
        if (observer !== this.observer) return;
        this.offscreen = !entries.at(-1).isIntersecting;
        if (!this.offscreen && this.pending) this.updateView();
      });
      this.observer.observe(this);
    }
    disconnectedCallback() {
      this.listeners.abort();
      this.observer.disconnect();
      this.observer = null;
      clearTimeout(this.idle);
      this.idle = null;
      this.offscreen = true;
    }
    urgent() {
      return false;
    }
    updateView(urgent = false) {
      if (!urgent && (this.idle || this.offscreen)) this.pending = true;
      else this.render();
    }
    html(body) {
      const card = this.shadowRoot.querySelector("ha-card");
      if (!card) return super.html(body);
      const template = document.createElement("template");
      template.innerHTML = body;
      // Reserve the previous footprint during temporary gaps in forecasts
      // and history. Explicit year changes and resizing may shrink it again.
      const layout = [this.seq, this.year, card.clientWidth].join("/");
      const height = this.layout === layout ? card.offsetHeight : 0;
      this.layout = layout;
      card.style.minHeight = height ? height + "px" : "";
      reconcile(card, template.content);
    }
    static getConfigElement() {
      return document.createElement("pjm-grid-watch-editor");
    }
    static getStubConfig() {
      return {};
    }
    getCardSize() {
      return 6;
    }
    stamp(t) {
      return new Date(t).toLocaleString(undefined, {
        timeZone: this.h.config?.time_zone || "UTC",
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
        timeZoneName: "short",
      });
    }
    render() {
      if (!this.h || !this.c) return;
      this.pending = false;
      const { roles: r, selected } = this.selection;
      const heading = `<header><div><div class="cap">Grid Watch · ${esc(selected?.split("|")[1] || "PJM")}</div><h2>${this.title}</h2></div><button id="refresh">Refresh</button></header>`;
      if (!Object.keys(r).length) {
        this.html(
          heading +
            notice(
              this.msg || "Choose one readable PJM installation in the editor.",
            ),
        );
      } else {
        const h = this.h,
          c = this.c;
        const power = Object.keys(fields).filter(
          (k) => c[k] && k !== "retail" && k !== "hvac",
        );
        let extras = "";
        if (!errors(c, h)) {
          for (const k of power)
            extras += tile(
              fields[k],
              fmt(reading(k, c, h)),
              ["imports", "exports"].includes(k) ? "kWh" : "kW",
            );
          const g = reading("grid", c, h),
            s = reading("solar", c, h);
          if (c.derive && !c.house && g != null && s != null)
            extras += tile("Derived load", fmt(g + s), "kW");
          if (c.hvac)
            extras += tile(
              "HVAC",
              usable(h.states[c.hvac]) ? h.states[c.hvac].state : "—",
            );
        }
        this.html(
          heading +
            this.body(r) +
            (errors(c, h) ? notice(errors(c, h)) : "") +
            (extras
              ? `<h3>Household · live</h3><div class="metrics">${extras}</div>${c.grid ? "<small>Net grid · positive import, negative export</small>" : ""}`
              : ""),
        );
      }
      const root = this.shadowRoot;
      root.querySelector("#refresh").onclick = () => this.reset();
      const year = root.querySelector("#year");
      if (year && this.year && year.value !== this.year) year.value = this.year;
      if (year)
        year.onchange = (e) => {
          this.year = e.target.value;
          this.last = null;
          this.render();
        };
      root.querySelectorAll("[data-outlook]").forEach(
        (b) =>
          (b.onclick = () => {
            this.index = +b.dataset.outlook;
            this.render();
          }),
      );
    }
  }
  class Rates extends Card {
    title = "Electric rates";
    body(r) {
      const st = (k) => this.h.states[r[k]],
        da = st("da_hrl_lmp");
      let metrics = "";
      for (const [k, label] of [
        ["zonal_lmp", "Real-time average · provisional"],
        ["da_hrl_lmp", "Day-ahead now"],
      ])
        if (r[k])
          metrics += tile(
            label,
            fmt(usable(st(k)) ? st(k).state : null),
            "$/MWh",
          );
      if (this.c.retail && !errors(this.c, this.h))
        metrics += tile(
          "Retail",
          fmt(reading("retail", this.c, this.h), 3),
          "¢/kWh",
        );
      const head = `<div class="metrics">${metrics}</div>`;
      if (!usable(da) || !da.attributes.hourly_prices?.length)
        return (
          head +
          notice(
            r.da_hrl_lmp
              ? "Day-ahead curve unavailable."
              : metrics
                ? ""
                : "Enable price sensors for this view.",
          )
        );
      return (
        head +
        priceDays(
          da.attributes,
          this.h.config?.time_zone || "UTC",
          this.index,
          Date.now(),
          false,
        ) +
        `<small>Today retrieved ${esc(da.attributes.as_of ? this.stamp(da.attributes.as_of) : "—")} · Tomorrow retrieved ${esc(da.attributes.tomorrow_as_of ? this.stamp(da.attributes.tomorrow_as_of) : "—")}</small>`
      );
    }
  }
  class Peaks extends Card {
    title = "System peaks";
    urgent(old) {
      const roles = this.selection.roles;
      return ["system", "zone"].some((scope) => {
        const id = roles["coincident_peak_prediction_" + scope];
        if (!id) return false;
        const a = old.states[id],
          b = this.h.states[id];
        return (
          usable(a) !== usable(b) ||
          ["peak_hour_active", "high_risk_day"].some(
            (k) => a?.attributes[k] !== b?.attributes[k],
          )
        );
      });
    }
    async load(entries, key) {
      const seq = this.seq;
      const boards = {},
        obs = {};
      await Promise.all(
        entries.map(async (id) => {
          try {
            boards[id] = await call(this.h, "pjm/peak_history", {
              entity_id: id,
            });
          } catch {
            boards[id] = null;
          }
        }),
      );
      if (seq !== this.seq || key !== this.last) return;
      const years = [
        ...new Set(Object.values(boards).flatMap((b) => Object.keys(b || {}))),
      ]
        .sort()
        .reverse();
      const year = years.includes(this.year) ? this.year : years[0];
      if (
        year &&
        this.c.history &&
        this.h.config?.components?.includes("grid_watch") &&
        Object.keys(meters(this.c)).length &&
        !errors(this.c, this.h)
      ) {
        await Promise.all(
          entries
            .filter((id) => boards[id]?.[year])
            .map(async (id) => {
              try {
                obs[id] = await call(this.h, "grid_watch/observations", {
                  entity_id: id,
                  year: +year,
                  meters: meters(this.c),
                  reverse: !!this.c.reverse,
                });
              } catch {
                obs[id] = null;
              }
            }),
        );
      }
      if (seq !== this.seq || key !== this.last) return;
      const initial = !this.years.length;
      this.boards = boards;
      this.observations = obs;
      this.years = years;
      this.year = year;
      const next = JSON.parse(key);
      next[0] = year || "";
      this.last = JSON.stringify(next);
      this.updateView(initial && !this.idle);
    }
    body(r) {
      const st = (k) => this.h.states[r[k]],
        entries = [
          "coincident_peak_prediction_system",
          "coincident_peak_prediction_zone",
        ]
          .map((k) => r[k])
          .filter((id) => id && this.h.states[id]);
      const key = JSON.stringify([
        this.year || "",
        errors(this.c, this.h),
        entries.map((id) => [id, this.h.states[id].attributes.top_five_peaks]),
      ]);
      if (this.last !== key) {
        this.last = key;
        this.observations = {};
        this.load(entries, key);
      }
      let html = this.years?.length
        ? `<h3>Tracked year <select id="year">${this.years.map((y) => `<option ${y === this.year ? "selected" : ""}>${esc(y)}</option>`).join("")}</select></h3>`
        : "";
      for (const [scope, label] of [
        ["system", "PJM system"],
        ["zone", "Zone"],
      ]) {
        const type = "coincident_peak_prediction_" + scope,
          id = r[type],
          p = st(type),
          sys = scope === "system";
        const roles = [
          ["instantaneous_" + (sys ? "total" : "zone") + "_load", "Load"],
          [(sys ? "total" : "zone") + "_short_forecast", "2-hour forecast"],
          [(sys ? "total" : "zone") + "_load_forecast", "Daily forecast"],
        ];
        if (!id && !roles.some(([k]) => r[k])) continue;
        const a = p?.attributes || {};
        const flags =
          a.peak_hour_active === true
            ? "Protection active"
            : a.high_risk_day === true
              ? "High risk"
              : usable(p) && a.high_risk_day === false
                ? "Normal risk"
                : "Risk unavailable";
        html += `<h3>${label} ${id ? "· " + flags : ""}</h3><div class="metrics">${roles.map(([k, n], i) => (r[k] || (!i && p) ? tile(n, fmt(usable(r[k] ? st(k) : p) ? (r[k] ? st(k) : p).state : null, 0), "MW") : "")).join("")}</div>`;
        if (!id) continue;
        if (!p) {
          html += notice("Peak source unavailable.");
          continue;
        }
        const rows = this.boards[id]?.[this.year]?.peaks || [],
          readings = this.observations[id];
        if (readings === null)
          html += notice(
            "Household history unavailable. Check shared settings.",
          );
        if (!rows.length)
          html += notice(
            this.boards[id] === null
              ? "History unavailable"
              : "No tracked readings for this year.",
          );
        const max = Math.max(1, ...rows.map((x) => x[1]));
        html += rows
          .map(([iso, mw], i) => {
            const t = Date.parse(iso),
              record = readings?.[Math.floor(t / 3600000) * 3600];
            const display = [];
            if (readings) {
              if (this.c.grid || this.c.imports)
                display.push("Net " + fmt(record?.net) + " kW");
              if (this.c.solar)
                display.push("Solar " + fmt(record?.solar) + " kW");
              if (this.c.house)
                display.push("Load " + fmt(record?.house) + " kW");
            }
            return `<article><span class="muted">0${i + 1}</span><div class="rank">${esc(this.stamp(t))}<div class="line"><div style="width:${(100 * mw) / max}%"></div></div></div><b>${fmt(mw, 0)} MW</b><small>${esc(display.join(" · "))}</small></article>`;
          })
          .join("");
      }
      return html || notice("Enable load or peak sensors for this view.");
    }
  }
  for (const [name, cls] of [
    ["pjm-grid-watch-editor", Editor],
    ["pjm-electric-rates", Rates],
    ["pjm-system-peaks", Peaks],
  ]) {
    if (!customElements.get(name)) customElements.define(name, cls);
    if (cls !== Editor) {
      window.customCards ??= [];
      if (!window.customCards.some((c) => c.type === name))
        window.customCards.push({
          type: name,
          name: cls === Rates ? "PJM Electric Rates" : "PJM System Peaks",
          description:
            cls === Rates
              ? "Grid Watch · Hourly prices for today and tomorrow"
              : "Grid Watch · System and zone forecasts, risk and annual peaks",
          preview: true,
        });
    }
  }
})();
