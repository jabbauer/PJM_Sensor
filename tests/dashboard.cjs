// Offline custom-element test with a synthetic HA registry and local Chromium.
const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict"),
  path = require("node:path");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH,
    headless: true,
  });
  try {
    for (const width of [375, 1080]) {
      const page = await browser.newPage({ viewport: { width, height: 1050 } });
      const failures = [];
      page.on("pageerror", (e) => failures.push(e.message));
      await page.setContent(
        "<style>body{background:#f3f7fa;font:14px system-ui;margin:10px}main{display:grid;gap:12px}</style><main></main>",
      );
      const modulePath = path.join(
        __dirname,
        "../custom_components/pjm/frontend/grid-watch.js",
      );
      await page.evaluate(() => {
        Date.now = () => Date.parse("2026-07-01T17:00Z");
      });
      await page.addScriptTag({ path: modulePath, type: "module" });
      await page.addScriptTag({ path: modulePath });
      assert.deepEqual(
        await page.evaluate(() => window.customCards.map((c) => c.name)),
        ["PJM Electric Rates", "PJM System Peaks"],
      );
      for (const zone of ["AEP", "COMED"]) {
        const report = await page.evaluate(async (zone) => {
          const wait = () => new Promise((r) => setTimeout(r, 20));
          const states = {},
            rows = [],
            calls = [];
          const ha = {
            config: {
              time_zone:
                zone === "AEP" ? "America/New_York" : "America/Chicago",
            },
            user: { id: 1 },
            states,
            callWS: async (m) => {
              calls.push(m.type);
              if (m.type === "pjm/sensors") return rows;
              if (m.type === "pjm/peak_history")
                return {
                  2025: { peaks: [["2025-08-01T14:30:00-05:00", 27777]] },
                  2026: {
                    peaks: [1, 2, 3, 4, 5].map((i) => [
                      "2026-06-" + (29 - i) + "T16:00:00-05:00",
                      (m.entity_id === "sensor.system" ? 155000 : 30000) -
                        i * 750,
                    ]),
                  },
                };
              throw Error("unexpected request");
            },
          };
          function source(role, id, state, attributes = {}) {
            states[id] = { state, attributes };
            rows.push({ role, entity: id, zone, entry: "sample" });
          }
          source("coincident_peak_prediction_zone", "sensor.renamed", 22134, {
            high_risk_day: true,
            peak_hour_active: false,
          });
          source("coincident_peak_prediction_system", "sensor.system", 142342, {
            high_risk_day: false,
            peak_hour_active: false,
          });
          source("total_load_forecast", "sensor.daily", 148605);
          source("total_short_forecast", "sensor.short", 145818);
          source("zone_short_forecast", "sensor.zshort", 22780);
          source("zone_load_forecast", "sensor.forecast", 23602);
          source("zonal_lmp", "sensor.rt", 18.7);
          source("da_hrl_lmp", "sensor.da", 26.41, {
            as_of: "2026-07-01T16:53Z",
            lmp_day: "2026-07-01",
            tomorrow_as_of: "2026-07-01T16:53Z",
            tomorrow_hourly_prices: Array.from(
              { length: zone === "AEP" ? 24 : 23 },
              (_, i) => ({
                start_utc: new Date(
                  Date.UTC(2026, 6, 2, (zone === "AEP" ? 4 : 5) + i),
                ).toISOString(),
                price: 20 + 8 * Math.sin(i * 0.56) + i / 4,
              }),
            ),
            hourly_prices: Array.from({ length: 24 }, (_, i) => ({
              start_utc: new Date(
                Date.UTC(2026, 6, 1, (zone === "AEP" ? 4 : 5) + i),
              ).toISOString(),
              price: 18 + 9 * Math.sin(i * 0.92) + i / 3 - (i === 3 ? 26 : 0),
            })),
          });
          states["sensor.da"].state = states[
            "sensor.da"
          ].attributes.hourly_prices.find(
            (row) => Date.parse(row.start_utc) === Date.now(),
          ).price;
          const main = document.querySelector("main");
          main.replaceChildren();
          const cards = window.customCards.map(({ type }) =>
            document.createElement(type),
          );
          const household = zone === "COMED";
          states["sensor.a"] = {
            state: "-2100",
            attributes: { unit_of_measurement: "W" },
          };
          states["sensor.b"] = {
            state: "4.5",
            attributes: { unit_of_measurement: "kW" },
          };
          const config = household
            ? { grid: "sensor.a", solar: "sensor.b", derive: true }
            : {};
          for (const c of cards) {
            c.setConfig(config);
            c.hass = ha;
            main.append(c);
          }
          await wait();
          const content = cards.map((c) =>
            c.shadowRoot.textContent.split("</style>").pop(),
          );
          const editor = cards[0].constructor.getConfigElement();
          editor.setConfig({ ...config, type: "custom:pjm-electric-rates" });
          editor.hass = ha;
          main.append(editor);
          await wait();
          let saved;
          editor.addEventListener(
            "config-changed",
            (e) => (saved = e.detail.config),
          );
          if (editor.shadowRoot.querySelector("#history,#save"))
            throw Error("unexpected history backend");
          const grid = editor.shadowRoot.querySelector(
            'select[aria-label="Grid power"]',
          );
          grid.value = "sensor.a";
          grid.dispatchEvent(new Event("change"));
          if (
            saved?.grid !== "sensor.a" ||
            saved?.type !== "custom:pjm-electric-rates" ||
            saved.source !== "sample|" + zone
          )
            throw Error("card editor failed to save");
          editor.shadowRoot.querySelector("#reverse").click();
          editor.remove();
          for (const card of cards) card.setConfig(config);
          await wait();
          return {
            content,
            calls,
            n: cards.length,
            gaps: cards[0].shadowRoot.querySelectorAll(".da-hour.gap").length,
            bars: cards[0].shadowRoot.querySelectorAll(".da-hour").length,
            overflow: document.documentElement.scrollWidth > innerWidth,
            reverse: saved.reverse,
          };
        }, zone);
        assert.equal(report.n, 2);
        assert.equal(report.bars, 48);
        assert.equal(report.gaps, zone === "AEP" ? 0 : 1);
        assert.equal(report.overflow, false);
        assert.ok(report.reverse);
        assert.match(report.content[1], /High risk/);
        assert.equal(
          report.content[1].includes("Derived load"),
          zone === "COMED",
        );
        assert.ok(
          report.calls.every((c) =>
            ["pjm/sensors", "pjm/peak_history"].includes(c),
          ),
        );
        const rates = page.locator("pjm-electric-rates"),
          peaks = page.locator("pjm-system-peaks");
        await rates.locator(".da-hour").nth(30).click();
        assert.match(await rates.locator(".da-read").innerText(), /Jul 2/);
        assert.equal(await peaks.locator(".rank").count(), 10);
        if (
          process.env.SHOTS &&
          (width === 375 ? zone === "AEP" : zone === "COMED")
        ) {
          for (const [name, card] of [
            ["rates", rates],
            ["peaks", peaks],
          ]) {
            await card.screenshot({
              path: path.join(process.env.SHOTS, name + "-" + width + ".png"),
            });
          }
        }
        await peaks.locator("#year").selectOption("2025");
        await page.waitForFunction(
          () =>
            document
              .querySelector("pjm-system-peaks")
              .shadowRoot.querySelectorAll(".rank").length === 2,
          null,
          { timeout: 2500 },
        );
        // Exercise a nested HA scroll container, including momentum after touchend.
        const scrolled = await page.evaluate(async () => {
          const wait = (ms) =>
            new Promise((resolve) => setTimeout(resolve, ms));
          const main = document.querySelector("main");
          main.style.cssText =
            "height:240px;overflow:auto;overflow-anchor:none;grid-auto-rows:max-content";
          const [rates, peaks] = main.children;
          const result = [];
          for (const card of [rates, peaks]) {
            const control = card.shadowRoot.querySelector(
              card === rates ? '.da-hour[aria-pressed="true"]' : "#year",
            );
            const selected = control.dataset.outlook || control.value;
            control.focus({ preventScroll: true });
            main.scrollTop = card === rates ? 90 : main.scrollHeight;
            await wait(430);
            const top = main.scrollTop;
            const render = card.render.bind(card);
            let count = 0;
            card.render = () => {
              count++;
              render();
            };
            const id = card === rates ? "sensor.rt" : "sensor.system";
            const update = (value, flags = {}) => {
              const old = card.h.states[id];
              card.hass = {
                ...card.h,
                states: {
                  ...card.h.states,
                  [id]: {
                    ...old,
                    state: value,
                    attributes: { ...old.attributes, ...flags },
                  },
                },
              };
            };
            card.dispatchEvent(new Event("touchmove"));
            update(41);
            card.dispatchEvent(new Event("touchend"));
            await wait(200);
            main.dispatchEvent(new Event("scroll"));
            update(42);
            update(43);
            await wait(210);
            if (count) throw Error("rendered during momentum");
            await wait(210);
            result.push(
              top > 0 &&
                main.scrollTop === top &&
                count === 1 &&
                control.isConnected &&
                card.shadowRoot.activeElement === control &&
                (control.dataset.outlook || control.value) === selected &&
                card.shadowRoot.textContent.includes(
                  card === rates ? "43 $/MWh" : "43 MW",
                ),
            );
            if (card === peaks) {
              main.dispatchEvent(new Event("scroll"));
              update(44, { peak_hour_active: true });
              if (!card.shadowRoot.textContent.includes("Protection active"))
                throw Error("delayed protection alert");
              update(45, { peak_hour_active: false, high_risk_day: true });
              if (
                !card.shadowRoot.textContent.includes("PJM system · High risk")
              )
                throw Error("delayed risk alert");
            }
          }
          await wait(420);
          const bar = rates.shadowRoot.querySelector(".da-hour");
          const states = rates.h.states;
          rates.hass = {
            ...rates.h,
            states: {
              ...states,
              "sensor.rt": { ...states["sensor.rt"], state: 88 },
            },
          };
          if (!rates.pending) throw Error("offscreen card redrawn");
          main.scrollTop = 0;
          await wait(450);
          if (
            !rates.shadowRoot.textContent.includes("88 $/MWh") ||
            !bar.isConnected
          )
            throw Error("offscreen update lost");
          const height = rates.offsetHeight;
          rates.hass = {
            ...rates.h,
            states: {
              ...states,
              "sensor.da": { state: "unavailable", attributes: {} },
            },
          };
          if (
            rates.offsetHeight < height ||
            !rates.shadowRoot.textContent.includes("curve unavailable")
          )
            throw Error("forecast gap collapsed card");
          main.style.cssText = "";
          return result;
        });
        assert.deepEqual(scrolled, [true, true]);
      }
      const results = await page.evaluate(async () => {
        const wait = () => new Promise((r) => setTimeout(r, 15)),
          calls = [];
        const states = {
          "sensor.grid": {
            state: "1250",
            attributes: { unit_of_measurement: "W" },
          },
          "sensor.sun": {
            state: "2",
            attributes: { unit_of_measurement: "kW" },
          },
          "sensor.in": {
            state: "2000",
            attributes: { unit_of_measurement: "Wh" },
          },
          "sensor.out": {
            state: "0.003",
            attributes: { unit_of_measurement: "MWh" },
          },
          "sensor.cost": {
            state: "0.15",
            attributes: { unit_of_measurement: "USD/kWh" },
          },
          "sensor.A": { state: "23", attributes: {} },
          "sensor.B": { state: "34", attributes: {} },
        };
        const h = {
          states,
          callWS: async (m) => {
            calls.push(m.type);
            return ["A", "B"].map((k) => ({
              role: "zonal_lmp",
              zone: k,
              entry: k,
              entity: "sensor." + k,
            }));
          },
        };
        const card = document.createElement("pjm-electric-rates");
        card.hass = h;
        async function show(c) {
          card.setConfig(c);
          await wait();
          return card.shadowRoot.querySelector("ha-card").textContent;
        }
        const source = "B|B";
        const multi = await show({});
        const editor = card.constructor.getConfigElement();
        editor.setConfig({ type: "custom:pjm-system-peaks" });
        editor.hass = h;
        await wait();
        let result;
        editor.addEventListener(
          "config-changed",
          (e) => (result = e.detail.config),
        );
        const sourcePicker = editor.shadowRoot.querySelector("#entry");
        sourcePicker.value = "B|B";
        sourcePicker.dispatchEvent(new Event("change"));
        if (result?.source !== "B|B") throw Error("Wrong installation");
        const denied = await show({ source: "old|REMOVED" });
        if (denied.includes("34 $/MWh"))
          throw Error("Switched to unrelated source");
        const late = document.createElement("pjm-electric-rates");
        let resolve;
        late.setConfig({});
        late.hass = {
          states,
          connection: 1,
          callWS: () => new Promise((r) => (resolve = r)),
        };
        late.hass = { states, connection: 2, callWS: async () => [] };
        resolve([
          { role: "zonal_lmp", entry: "A", zone: "A", entity: "sensor.A" },
        ]);
        await wait();
        if (late.rows.length)
          throw Error("stale discovery survived account change");
        const solar = await show({ source, solar: "sensor.sun" });
        const battery = await show({
          source,
          solar: "sensor.sun",
          grid: "sensor.grid",
        });
        const pair = await show({
          source,
          imports: "sensor.in",
          exports: "sensor.out",
          retail: "sensor.cost",
        });
        const signed = await show({
          source,
          grid: "sensor.grid",
          reverse: true,
        });
        const bad = await show({ source, grid: "sensor.in" });
        const dup = await show({
          source,
          grid: "sensor.grid",
          solar: "sensor.grid",
        });
        states["sensor.grid"].state = "unavailable";
        const offline = await show({ source, grid: "sensor.grid" });
        return {
          multi,
          solar,
          battery,
          pair,
          signed,
          bad,
          dup,
          offline,
          calls,
        };
      });
      assert.match(results.multi, /Choose one/);
      assert.match(results.solar, /34/);
      assert.doesNotMatch(results.solar, /Grid power/);
      assert.doesNotMatch(results.battery, /Derived load/);
      assert.match(results.battery, /1.25/);
      assert.match(results.pair, /2 kWh/);
      assert.match(results.pair, /3 kWh/);
      assert.match(results.pair, /15 ¢/);
      assert.match(results.signed, /-1.25/);
      assert.match(results.bad, /check access and units/);
      assert.match(results.dup, /distinct/);
      assert.match(results.offline, /—/);
      assert.ok(results.calls.every((x) => x === "pjm\/sensors"));
      assert.deepEqual(failures, []);
      await page.close();
    }
    console.log(
      "PASS: two card pickers, editor, synthetic AEP and COMED at 375 and 1080",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
