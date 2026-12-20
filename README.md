# PJM Sensor

**Version 2.4.0b1 (local preview)** — PJM grid load, load forecasts, coincident-peak predictions, and zonal electricity prices for Home Assistant.

This release targets **Home Assistant 2026.10 or later**. It uses an HA-managed HTTP session shared by PJM entries and HA's validation engine. NumPy is pinned to the version in the HA 2026.10 dependency constraints. Earlier HA releases are not declared supported by this package.

[Account setup](#pjm-data-miner-2-prerequisites) · [Installation](#installation) · [Dashboard cards and screenshots](#optional-dashboard-cards) · [Integration settings](#changing-settings)

## PJM Data Miner 2 prerequisites

Before configuring automated access with your own key, obtain a PJM Tools account and a **Data Miner 2 Non-Member API** subscription. A PJM login alone does not grant API access. See the [PJM Data Miner API Guide](https://www.pjm.com/-/media/DotCom/etools/data-miner-2/data-miner-2-api-guide.ashx?la=en#page=4).

**Permitted use.** PJM limits non-member use of the data and tools to internal business purposes. Do not redistribute the data or publish derived data under this option. Review [PJM’s Data Miner terms and access limits](https://www.pjm.com/markets-and-operations/etools/data-miner-2.aspx) before applying. If you are unsure whether your intended use qualifies, ask PJM before making the confirmation.

1. **Create a username.** Use [PJM Account Manager registration](https://accountmanager.pjm.com/accountmanager/pages/public/new-user.jsf) or choose **Sign up → Register** in the [PJM API Portal](https://apiportal.pjm.com/). Complete the email activation and set your password. If you already have a PJM Tools username, use it. If you need help creating one, email Account Manager first and follow the instructions PJM sends you.
2. **Request API access.** Email [accountmanager@pjm.com](mailto:accountmanager@pjm.com) from your registered address. Use the subject **Data Miner 2 non-member API access request**. Include your Account Manager user ID and registered email address. If the statement accurately describes your use, include the wording from PJM’s API guide.

   > I confirm that the PJM Data will be used for internal business purposes only.

   If Account Manager has requested the shorter wording below, use it instead.

   > I confirm that the Data will be used for internal business purposes only.

3. **Complete the request.** Follow PJM’s emailed instructions for the username and API subscription. Wait for confirmation of access. If you receive no response, forward your original request to [PJM Member Support](mailto:custsvc@pjm.com) at **custsvc@pjm.com** and include the date you first contacted Account Manager. [PJM support contact reference](https://www.pjm.com/-/media/DotCom/etools/emkt/intraday-offers-education.ashx#page=46).
4. **Retrieve your key.** Sign in to the [production API Portal](https://apiportal.pjm.com/). Open **Profile → Subscriptions**, locate the active **Data Miner 2 Non-Member** subscription and select **Show** beside **Primary key**. Copy that key into the PJM Sensor subscription key field during [installation](#installation). Keep your password and API key out of emails, screenshots and GitHub issues.

### Non-member API limit

PJM allows **at most six data connections per minute** for non-members. Account for scripts, other Home Assistant installations and any other clients sharing your access. This integration shares a local budget of six request starts per rolling 61 seconds across its entries. Each page and retry uses a slot. The integration cannot coordinate with external clients. If you receive HTTP 429, let the automatic retry timer expire and check other clients before requesting another refresh.

## Startup and shared request budget (Stages 5A–5B, development branch only)

Every PJM entry in one Home Assistant process shares six starts per rolling 61 seconds, including the one-second guard. Key retrieval, each page and each retry consume one start. Identical concurrent requests share a send. Matching load and forecast consumers can also reuse successful readings during the same five-minute UTC cycle. A regional load reading requires its own source timestamp. Repeated timestamps cannot add another load history sample.

An HTTP 429 pauses all entries according to Retry-After, or 60 then 120 seconds plus jitter when absent. Timeouts, connection failures and server errors have bounded retries. Each operation gets at most three attempts per page. A local queue wait does not imply a provider rejection. Entries keep their polling schedules. No settings or entity migrations are needed.

Home Assistant registers the sensors and restores stored peaks and curtailment usage locally. The first PJM setup in each Core process starts a **61-second quiet period**. Manual refreshes during that interval join the scheduled initial update. Reloading a configuration entry cancels its outstanding work and retains the existing deadline, recent sends and cooldown. A second Core restart starts a new quiet period. On reload, the first requests wait for local registration so restoring peak sensors can share the first load reading. External clients remain outside this limit.

With a configured key, all eight standard feeds selected and immediate responses, the first six requests can start at second 61. These cover shared load, real-time pricing, two short forecasts, two-day pricing and one daily forecast. The remaining daily forecast can start at second 122. Key retrieval, pagination, provider cooldown or outages can extend these times. Debug logs count queue seconds, shared reads, attempts and provider rejections separately.

Until the first reading, expect unavailable values. A restored declaration can show its flags with an unknown MW reading. An active checkpoint can continue only until the earliest of its original deadline, remaining budget or next local hour. A stored risk flag alone cannot activate protection. Elapsed active time counts against the daily allowance. Reducing the allowance preserves recorded usage, even when it exceeds the new cap. First-arm restrictions reset at local midnight. For automations, distinguish unavailable or unknown state from a zero price or an all-clear signal.

## Annual peak archive

Back up your Home Assistant configuration **before the first January update** if you want to retain the current board across an upgrade. Version 2.3.1 clears prior-year entries at rollover. This development branch snapshots the available records on first load and updates a private local archive as peaks are recorded. No sensor selection or extra API key is required.

Each prediction entity retains up to five tracked peaks per calendar year indefinitely. The current year is provisional. The live `top_five_peaks` list still starts fresh on January 1 in Home Assistant's time zone. Archived records never set the live threshold or spend curtailment minutes. The archive cannot restore already erased years or certify that a full summer was observed.

If archive verification fails, the integration logs the failure, retains the previous live store and retries on updates. Check storage availability and keep the backup. Pending observations are recoverable after restart only if their journal write succeeded. Restore from a verified backup in an isolated instance before attempting recovery. Do not replace a newer live board with an old copy.

Dashboards can read archived years through the authenticated Home Assistant WebSocket command `{"type":"pjm/peak_history","entity_id":"sensor.coincident_peak_prediction_pjm_rto"}`. Use your prediction entity ID. Read permission is required. Each year contains offset-aware timestamp and MW pairs in `peaks`, local dates, time zone, coverage, revision, snapshot time and a provisional flag. An empty object means no matching history. The command performs no PJM polling. Household billing and the Grid Watch dashboard are separate local companion features.

## Installation

Add `https://github.com/jabbauer/PJM_Sensor` as a custom integration repository in HACS, download it, and restart Home Assistant. For a manual install, copy **`custom_components/pjm`** into your HA configuration directory, then restart. The directory must be named `pjm`.

Open **Settings → Devices & services → Add integration → PJM Sensor**. Choose your zone, paste the production subscription key obtained [above](#pjm-data-miner-2-prerequisites) and select your sensors. The form also supports a limited setup without a personal key. Its three-sensor cap is a local configuration limit and does not change PJM’s terms or connection limit. Saved option changes reload the integration automatically.

If upgrading from an old manual install, back up your configuration and remove the obsolete `custom_components/PJM_sensor` code directory after installing the canonical `pjm` directory. Do not delete the integration's configuration entry or `.storage` files. Existing schema-1 entries migrate to schema 2, retaining sensors, zone, thresholds and API key. Schema-2 entries remain schema 2.

## Upgrading from v2.3.1

**Keep the existing PJM Sensor entry.** The 2.4 preview uses the same integration domain, schema and sensor identifiers. You do not need to add the integration again, re-enter your key or rebuild automations.

1. On Home Assistant 2026.10 or later, take a backup including `.storage`. Note your entity IDs, current five peaks and daily curtailment limit. Choose a time outside active peak protection. Upgrade before January rollover to capture the previous board.
2. Once published, use **Update** in HACS. For a manual preview, replace only the complete `custom_components/pjm` code folder with the folder from the package. Keep your configuration and storage files intact.
3. Restart Core once. PJM requests wait **61 seconds** after startup. With all feeds enabled, some requests may wait until second 122 or longer. Check that automations handle `unknown` and `unavailable` explicitly while readings return.
4. Verify the original entity IDs, disabled sensors, zone, protection settings and tracked peaks. Existing entries start with compatibility polling. Optimized polling and dashboard cards are optional. Today's `hourly_prices` stays on the same sensor, with tomorrow's data exposed separately when published.

**Rollback.** Remove any new PJM cards from your dashboards, choose **Redownload** in HACS and select v2.3.1, or replace the complete code folder with the v2.3.1 copy. Restart Core and verify your settings. Shared settings edited in this preview remain readable by v2.3.1. It ignores the new polling option and archive and still clears the live board in January. Keep the backup for recovery.

## Optional dashboard cards

PJM Sensor includes **PJM Electric Rates** and **PJM System Peaks**. Add either card or both to a dashboard you choose. They work with PJM data alone. Solar, household meters, HVAC Manager and a separate Grid Watch installation are optional.

### Add a card

1. [Install PJM Sensor](#installation) and configure at least one zone. After updating the integration files, restart Home Assistant and refresh your browser or reopen the companion app.
2. In **Settings → Devices & services → PJM Sensor → Configure → Choose sensors**, enable the inputs you want to display. The cards discover enabled PJM sensors that your account can read, including renamed sensors.
3. Open your dashboard, choose **Edit dashboard → Add card**, and search for **PJM**. Select **PJM Electric Rates** or **PJM System Peaks**.
4. If several installations are available, choose the **PJM installation and zone** in the editor. The suffix identifies the entry. Leave the optional fields empty for a PJM-only view. Choose **Save**, then **Done**.

Home Assistant loads the bundled JavaScript module automatically while a PJM entry is loaded. This works with UI and YAML dashboards. You do not need to copy files into `www`, add a Dashboard resource, or install a second HACS package. Registration leaves dashboard layouts and manually added resources untouched. The cards read Home Assistant data. **Refresh** reloads card data without sending requests to PJM or issuing device commands.

### PJM Electric Rates

Enable **Day-ahead hourly LMP** for the two-day chart and **Real-time zonal LMP** for the provisional hourly average. The chart compares wholesale prices in $/MWh on a shared scale. Select an hour to see the date, local time and price. Averages exclude striped gaps. The final Central hour can remain blank until the next Eastern publication. Before publication you will see **Awaiting publication**.

![PJM Electric Rates showing two published days with a missing final hour and optional household power](docs/images/rates-1080.png)

### PJM System Peaks

Enable **system** or **zone** coincident peak prediction for risk flags and tracked peaks. Add the corresponding load and forecast sensors for live MW and forecast tiles. Select **Tracked year** to compare archived years. Live risk and load stay current when viewing an earlier year. The ranked readings are locally tracked observations and may differ from PJM’s final results.

![PJM System Peaks showing the year selector, separate system and zone risk flags, forecasts and ranked peaks](docs/images/peaks-1080.png)

These screenshots use simulated data. See the PJM-only mobile examples for [Electric Rates](docs/images/rates-375.png) and [System Peaks](docs/images/peaks-375.png).

### Optional household inputs

Choose your own entities in each card’s editor. Clear a selection to remove it. Each input needs a distinct entity.

| Editor field | YAML key | Configuration |
|---|---|---|
| Grid power | `grid` | Signed net power in W, kW or MW. Enable `reverse` if positive means export. |
| Solar power and household power | `solar`, `house` | Independent power readings in W, kW or MW. Use `derive: true` only if grid and solar share a measurement boundary, there is no direct household reading, and no battery or other generation changes the balance. |
| Import and export energy | `imports`, `exports` | Select both cumulative counters in Wh, kWh or MWh. The card displays kWh. |
| Retail price | `retail` | Electric Rates only. Accepts $/MWh, USD/MWh, $/kWh, USD/kWh, ¢/kWh or c/kWh. Displays cents/kWh separately from wholesale prices. |
| HVAC status | `hvac` | Displays the selected entity’s state. No thermostat controls. |

Live household readings need no additional backend. The separate Grid Watch History backend, if already installed, can enable household observations at tracked peaks. It is outside the PJM Sensor package. Only administrators can confirm changes to its shared meter mapping.

### YAML alternative

For one installation, paste this example into a manual card to stack both views. Remove either list item for a single view. For multiple installations, use the visual editor to select the correct source and copy its generated `source` value from the code editor.

```yaml
type: vertical-stack
cards:
  - type: custom:pjm-electric-rates
  - type: custom:pjm-system-peaks
```

### Troubleshooting

- **Card missing or custom element not found** — Confirm the installed version contains `custom_components/pjm/frontend/grid-watch.js`, a PJM entry is loaded, and Home Assistant is outside safe mode. Hard-refresh the browser. If you previously registered the standalone preview `/local/pjm-grid-watch.js`, remove that preview resource to avoid loading an older definition first. Other custom cards can stay installed.
- **Missing data** — Check the selected installation, sensor selection and entity permissions. Allow for the 61-second startup delay and the time needed for queued requests. Use **Refresh** after enabling sensors. Unavailable values appear as gaps or dashes.
- **Removing cards** — Delete the cards in the dashboard editor before removing PJM Sensor. Unloading the last entry stops registering the module for new page loads. Your saved dashboards are never edited automatically.

## Changing settings

In Home Assistant, open **Settings → Devices & services → PJM Sensor → Configure**. Version 2.3.1 uses one form. Review the selected sensors and zone before saving. A change reloads the PJM entry automatically and may briefly interrupt its entities. You do not need to restart Home Assistant Core to edit settings. Installing new integration code is a separate step.

### Development branch menu

Configure opens the menu below. Reconfigure goes directly to **Utility zone and API key**. A blank replacement keeps the stored key. If removing the key would leave more than three sensors, or the new zone does not support day-ahead prices, the same flow opens **Choose sensors**. Review both changes before saving. Cancel to discard the entire change.

Saving during protection is blocked until the displayed recheck time. A stale editor must be reopened. A failed reload attempts to restore the old settings once and posts a Home Assistant notification. Changes retain the current day's observed maximum and activation time for unchanged regions.

| Group | What you can change |
|---|---|
| Choose sensors | Select the price, load, forecast and peak entities Home Assistant provides. Review affected entities before removing inputs used by automations. |
| Day-ahead price updates | Choose five-minute compatibility polling or optimized morning polling. Real-time pricing keeps its five-minute schedule. |
| Peak risk thresholds | Set the PJM system and utility zone load thresholds in MW. These affect `high_risk_day`. Optional experimental diagnostics only log comparisons. |
| Peak signal sensitivity and maximum curtailment | Choose the strategy and daily minutes for `peak_hour_active` in each region. Saving preserves time already used. Your automations determine how devices respond. |
| Utility zone and API key | Change your utility zone or keep, replace or remove the PJM key. A zone change may affect entity IDs. |

**Example.** With a zone threshold of 20,000 MW and a fifth-highest recorded peak of 21,000 MW, the risk calculation uses 21,000 MW. A forecast of 20,580 MW reaches the 98% trigger. A high-risk day does not mean the active-hour signal stays on all day. Its timing and duration depend on the selected strategy and remaining minutes. The unused legacy accuracy value stays in existing entries and is hidden from the forms.

### Day-ahead schedules

Compatibility is the default. The utility zone selects the pricing node. Home Assistant’s configured time zone defines the delivery day and displayed hours. Optimized polling is opt-in and applies only when the sole missing interval is the final local hour beginning at the next Eastern midnight. The next probe is due in 30 minutes or at noon Eastern (11 AM Central), whichever comes first. Eastern households keep five-minute recovery for any incomplete day. Selecting another utility zone does not shift the household clock. Normal five-minute updates continue to select the current price, including both fall 1 AM intervals. From noon Eastern, the same request also checks for the next market publication, even if today is complete. Routine probes stop when today and all expected intervals from that publication are present. Failures or other gaps resume five-minute recovery. Skips never change the retrieval timestamp.

To request a correction or react to a confirmed publication, call the **PJM Sensor refresh day-ahead prices** action (`pjm.refresh_day_ahead`) on the price entity. It uses the same startup gate and request budget. No separate feed is required. On an ideal aligned day this reduces 132 morning probes to 22. An early release can appear up to 25 minutes later plus scheduler and provider delays. These are scheduling estimates.

PJM-only installations need no other integration. When paired, install HVAC Manager with version 1 polling recognition first. An unrecognized consumer retains compatibility behavior. Select compatibility before reverting the consumer. Commission over seven complete delivery days before release.

## Sensors

- PJM system and zonal instantaneous load, in MW.
- Daily and two-hour load forecasts.
- Real-time zonal LMP, averaged over the requested feed rows, in $/MWh.
- Day-ahead hourly LMP for supported transmission zones, in $/MWh.
- Coincident-peak prediction sensors for the system and configured zone. Their numeric state is observed load; predictions and curtailment status are attributes.

## Peak-hour control

`peak_hour_active` is the curtailment signal. It is evaluated after load updates and by a separate hour-boundary callback using the latest available inputs. A late callback records its actual execution time; it cannot retroactively cover the beginning of an hour. Network, event-loop and downstream automation delays can still affect physical dispatch.

| Cover mode | Policy | Maximum policy span | Default daily elapsed-time cap |
|---|---|---:|---:|
| Secure | Prefer on-hour; mid-hour first activation permitted | First arm's clock hour, with existing lock behavior | 60 minutes |
| Intermediate | Cover-first; normally first arms during minutes 0–6; conditional extension | Up to 2 clock hours | 120 minutes |
| Reliable | Broader cover; less climb waiting; conditional extensions | Up to 3 clock hours | 120 minutes |

The `max_daily_curtailment_minutes` option defaults to **120** and accepts 1–180 minutes. The effective cap is the smaller of that setting and the mode's 60/120/180-minute limit. Reliable can therefore use three hours only if you explicitly raise the daily setting. All active intervals, including lock reactivations, share the same elapsed-time allowance. The cap is per prediction entity, not a combined household or physical-device budget.

Usage and first-arm information are checkpointed to HA storage and carried through reloads. After an interrupted active checkpoint, downtime is charged up to the protection deadline. Corrupt/unreadable budget storage disables the signal for the remainder of that local day. Accounting resets at local midnight. HA must be running for timers to execute; your device automations remain responsible for device behavior during outages.

Secure remains the setup and migration default. Intermediate is the preferred candidate for the two-hour objective based on our reconstructed-input simulations, not a guarantee of five-event capture. The 2.3.0 replay covered five of five observed proxy peak hours with aligned polling, but only three complete hours with a two-minute poll shift. Do not present those results as official settlement accuracy or measured 2.3.1 production performance.

### Settings and attributes

- Zonal/system peak threshold defaults: **18,000 / 150,000 MW**. Upgrades preserve previously saved thresholds.
- High-risk factor: **0.98 × max(configured threshold, fifth stored peak)** when five peaks are present. A previously seen high-risk condition can remain latched during the day.
- `cover_mode`, `high_risk_day`, `saw_high_risk`, `prediction_time_locked` explain policy state.
- `actual_activation_time` is the actual most recent activation timestamp, separate from the legacy `predicted_peak_time` decision-hour label.
- `curtailment_minutes_used` is usage accounted at the most recent decision; `max_daily_curtailment_minutes` is the effective cap.
- `predicted_peak`, `observed_peak`, `observed_peak_time`, `top_five_peaks`, forecast derivatives and learning diagnostics remain available.
- The five-peak history remains visible through December and resets on **January 1 in the Home Assistant time zone**. If HA is offline then, it catches up on the first update after restart. The reset marker is saved so reloading does not clear the current year's board again.
- `integration_version` is `2.4.0b1`. Compatible learned-bias data retain their existing internal schema tag.

## Day-ahead hourly prices

The existing day-ahead sensor requests today and tomorrow together in one UTC window for the configured zone's mapped pricing node. **`hourly_prices`** is the authoritative list of `{start_utc, start_local, price}` intervals. It retains both repeated autumn hours and handles 23/25-hour days. Numeric attributes `0`–`23` are convenience views in the HA time zone; a missing or repeated hour is `null` rather than an invented average. The current state selects the matching UTC interval.

**If a refresh fails or the current interval is missing, keep the last published price as the best available estimate.** `price_stale` then becomes true; `price_interval_start` and `price_as_of` retain that price's provenance. `as_of` describes the latest fetched curve, which can differ from the retained state's provenance. With no price ever received, the sensor is unavailable until it obtains one. The two local curves are cached by entry, zone and pricing node. At local midnight the sensor promotes the next curve with its original timestamps and tries to revalidate it. On restart it checks the saved time zone, node and delivery intervals before reusing prices.

The existing entity adds four attributes. No extra sensor is needed.

| Attribute | Meaning |
| --- | --- |
| `tomorrow_lmp_day` | Next local date after `lmp_day`. |
| `tomorrow_hourly_prices` | Published next-day intervals using the same fields and $/MWh as `hourly_prices`. Empty before publication. |
| `tomorrow_as_of` | UTC retrieval time of the accepted next-day data, or null. |
| `tomorrow_complete` | True only when every actual hour of tomorrow's local date is present, including both repeated hours in autumn. |

On a normal Central day the next Eastern market publication covers today's last hour and 23 hours of tomorrow. That is sufficient to stop requests even though `tomorrow_complete` remains false. Eastern households normally see all 24 tomorrow hours. Incomplete or corrected prices never become forecasts. Use UTC interval starts when comparing across clocks.

 Day-ahead pricing is offered only for mapped supported zones, not the PJM-RTO aggregate. The setup form rejects unsupported combinations.

## How to interpret peaks and prices

**Tracked peaks.** The annual `top_five_peaks` list ranks observed instantaneous readings. A short spike can win a day, and the list can include weekends, holidays and winter dates. The 98% risk threshold and cover modes are integration policies. Neither a stored peak nor an activation proves that the full official hour was covered.

**PJM capacity.** [PJM Manual 19, §4.3, Peak Load Allocation](https://www.pjm.com/-/media/DotCom/documents/manuals/m19.ashx#page=20) explains why the regional result can differ. For June through September, PJM adds estimated load reductions to hourly metered load, finds each eligible weekday's maximum excluding holidays, then selects the five highest daily results. For example, [PJM designated July 3, 2026 a holiday](https://www.pjm.com/-/media/DotCom/committees-groups/subcommittees/las/2026/20261218/20261218-item-05---review-of-preliminary-summer-2026-loads.pdf#page=2). In the [2026 results](https://www.pjm.com/-/media/DotCom/planning/res-adeq/load-forecast/summer-2026-peaks-and-5cps.pdf#page=1), hour ending 18 Eastern covers 4–5 PM Chicago time. Other hours can qualify.

**ComEd transmission.** [PJM tariff Attachment M-2, Part I, §§2–4](https://www.pjm.com/pjmfiles/directory/etariff/MasterTariffs/23TariffSections/18111.pdf) uses ComEd's own five summer peak hours on distinct days for network service. The ComEd row at PJM's regional peaks answers a different question. The customer contribution (NSPLC) uses loss-adjusted demand and system scaling. [ComEd Hourly Pricing, Rate BESH, Sheet 37.1](https://www.comed.com/cdn/assets/v3/assets/blt3ebb3fed6084be2a/blt86ebee5fe6ed02f8/6aa02102cad5be96d2a2b30d/2026_Ratebook.pdf?branch=prod_alias#page=64) applies a monthly kW charge beginning January 2027. A negative household reading alone does not establish a retail credit.

**Market timing and polling.** [PJM Manual 11, §2.3.1, Bidding & Operations Time Line](https://www.pjm.com/-/media/DotCom/documents/manuals/m11.ashx) describes the day-ahead market schedule. The 1:30 PM Eastern posting target does not guarantee every Data Miner row is available then. [Data Miner access rules](https://www.pjm.com/markets-and-operations/etools/data-miner-2.aspx) limit non-members to six connections per minute. The development branch’s 61-second startup wait is an integration safeguard against a second burst after a reboot. PJM does not prescribe that delay.

**Planned forecasting.** A separate experimental RTO ranking will apply Manual 19 eligibility in Shadow. Existing automations will continue to use the live list and flags. This ranking is outside the archive change.

## Experimental diagnostics

`experimental_coincident_logic` defaults to false. When enabled, a shadow probability model exposes `*_experimental` attributes, persists its own weights/prior, and writes `pjm_pmf_shadow.jsonl` under the HA configuration directory with size-based rotation. It does **not** control production `peak_hour_active`. Keep experimental logging opt-in.

## Development and validation

Run offline regression checks in the supported Home Assistant environment. The upgrade replay requires a Git checkout containing the v2.3.1 commit (fetch the tag in shallow clones). It runs the published code against temporary storage and synthetic credentials.

```sh
python -m unittest discover -s tests -v
python tests/ha_smoke.py
python tests/ha_startup.py
python tests/ha_upgrade.py
python -m compileall -q custom_components/pjm
```

To exercise the bundled cards, install `playwright-core` in a development environment, set `CHROME_PATH` to your browser executable and run `node tests/dashboard.cjs`. Set `SHOTS` to `docs/images` to regenerate the four sample images. The fixtures use synthetic entities and never contact PJM.

The tests execute real source methods with deterministic HA/network adapters. They cover budget accounting, deadlines, restart/reload behavior, stale load, price time zones/DST, retained stale prices, HTTP failures, migration and metadata. They do not replace a clean HA install/upgrade test. The GitHub workflow adds package imports and form-schema checks on the declared minimum HA version; it must pass before a stable release is tagged.

Local research, historical snapshots, household exports and simulation results are excluded from Git by `.gitignore`. Release artifacts contain integration code and documentation, not those local datasets.

See [CHANGELOG.md](CHANGELOG.md) for the 2.3.1 changes.
