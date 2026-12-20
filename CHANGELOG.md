# Changelog

## 2.4.1

- Keep the Electric Rates and System Peaks cards in place during live updates. Preserve the selected hour, year and keyboard focus.
- Combine routine updates until scrolling has stopped for 350 ms and postpone offscreen redraws. Peak risk and protection changes display immediately.
- No sensor or configuration migration is required. Reload the dashboard after updating to load the new card module.

## 2.4.0

- Upgrade in place from v2.3.1. Preserve zero MW thresholds and legacy accuracy values during edits. Save shared settings where v2.3.1 can read them on rollback. See the [upgrade and rollback instructions](README.md#upgrading-from-v231).
- Share a request budget across PJM entries and delay initial polling by 61 seconds after Core startup. Automations may see unavailable readings during startup.
- Archive each year's tracked peaks locally while keeping the live board on its annual reset cycle.
- Add tomorrow's prices to the existing day-ahead sensor and offer optional optimized polling. Compatibility polling remains the default.
- Separate sensor selection from utility zone and API key settings. Clarify the controls for high-risk days and active peak hours. Hide the unused accuracy field while preserving saved values.

- Bundle PJM Electric Rates and PJM System Peaks with PJM Sensor. Home Assistant automatically loads one versioned frontend module across all configured entries. Users choose which cards and local meters to display. No existing dashboard layout is changed.
- Document the card picker, optional household fields, YAML configuration and mobile and desktop layouts.

## 2.3.1

- Retain the five coincident peaks through December and reset on local January 1, with restart catch-up and a persisted once-per-year marker.
- Base the release on the installed 2.3.0 source, preserving Secure, Intermediate, Reliable, optional shadow diagnostics, and day-ahead prices.
- Evaluate peak-hour policy at scheduled hour boundaries without waiting for HTTP; publish actual activation timestamps separately from decision-hour labels.
- Enforce a configurable daily elapsed-time budget after every policy branch, including locks; persist usage across reloads/restarts and schedule budget expiry. Default maximum is 120 minutes, further limited by the cover mode.
- Reload sensors when saved configuration changes. Preserve the configuration-entry schema and existing options during upgrades; keep Secure as the migration default.
- Replace legacy timeout contexts with bounded, context-managed HTTP requests; reject redirects and HTTP error statuses, and remove unused SciPy and async-timeout dependencies.
- Parse day-ahead prices by UTC interval, preserve repeated DST hours, and use HA-local date boundaries. Keep the last numeric price on failed or incomplete refreshes, with explicit stale/provenance attributes.
- Validate day-ahead zone selection, mask the API-key input, and include English form labels/errors.
- Package the integration under `custom_components/pjm`, correct `cloud_polling`, and target HA 2026.10+ with matching NumPy dependency constraints.
- Add regression checks and a GitHub validation workflow; exclude local research and household datasets from release commits.

2.3.0 and 2.2.0 source snapshots remain available in local ignored analysis directories for reproducible comparisons. No installation is automatically changed by preparing this release.
