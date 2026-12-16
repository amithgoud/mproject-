# SeamGuard-Omni floor console: UI notes

Run (from d:\mproject):

    .venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

Config lives in `.streamlit/config.toml` (dark base, orange primary, headless, no usage stats).

## Information architecture
Left rail: six views (radio) and the inference mode (1 / 2 / 3). Views:

| View | Purpose | Mode gating |
|---|---|---|
| Line Console | Setup form, live risk (4 heads), OOD/OEM state, in-situ evidence cards | Telemetry card needs Mode 2, image card Mode 3 |
| What-If Lab | Levers with OEM rails, scenario vs baseline bars with uncertainty whiskers, delta tiles, 1-D sensitivity sweep | none |
| Recourse Studio | Counterfactual candidates, Pareto front (plotly), "Load into What-If Lab" (never applies to a machine) | none |
| Telemetry and Vision | Seam trace + prefix anomaly score (Mode 2); image classifier, Grad-CAM, YOLO boxes, Dinomaly map (Mode 3); sample or upload | locked in Mode 1; image part locked below Mode 3 |
| Manual Copilot | Chat-like RAG, 5-step gate strip, citations, abstention explanation | none |
| Model Ledger | Benchmark charts with Bayes-ceiling reference, calibration vs constant-prior Brier, real vs synthetic banners | none |

Evidence classes are visually separate: panel headers carry a tag and edge colour (PREDICTION orange, OOD / GUARDRAIL amber,
SIMULATED RECOURSE blue, MANUAL EVIDENCE green, SCENARIO orange on warm fill). A synthetic-data banner, the "advisory only"
pill and a human-in-the-loop notice are on every view.

## Design system
- Palette (ui.P / theme.css): bg #13110E, surfaces #1B1814 / #242018, line #383128, text #E8E1D4, muted #9C9385, single accent thread-orange #FF6A1A.
  Status colours (green/amber/red) are only used for state, always with a text label. Defect identity in multi-line charts: orange, steel blue, sand, teal.
- Type: Bahnschrift (Windows DIN-like) with Segoe UI / system fallbacks; Cascadia Mono / Consolas for every number. No bundled font files.
- Shapes: square corners, 1 px rules, no gradients, no emoji. Motion: bar width transitions (0.35 s) and a 0.4 s delta slide.
- Streamlit chrome (header, menu, footer, collapse button) hidden in `assets/theme.css`; widgets restyled there.
- Charts: `ui.style_fig` applies the shared plotly template (transparent paper, panel plot area, mono ticks, no mode bar).
- Interaction: `st.session_state` holds baseline `S`, lab scenario `L`, last telemetry / vision / recourse results. Widgets are re-seeded from `S`/`L`
  each render so state survives view switches. Console and Lab are `st.fragment`s (slider drags rerun only that view). Scoring is cached
  (`st.cache_data`, keyed by the full row). Every model call is wrapped; failures render an `error_state` card, never a traceback.

## File map
- `app/streamlit_app.py`  entry, rail, routing, last-resort error guard
- `app/ui.py`  palette, CSS injection, HTML components (panel_head, stat, rail, meter, empty/error state), plotly template
- `app/state.py`  lever definitions, style catalogue, session init, cached `score` / `sweep`, widget helpers
- `app/backend.py`  adapter to the model stack (below)
- `app/views/*.py`  console, lab, recourse, telemetry, copilot, ledger, common
- `app/assets/theme.css`  all CSS

## Backend adapter contract (`app/backend.py`)
Facade `src.service.inference` is used when it exposes load_assets / predict_stage1 / recourse / rag_answer / list_results and
`load_assets()` succeeds; otherwise the legacy objects are loaded directly (tabular_bundle.pkl + tabm_temporal.pt, old DiCE/BO, old RAG classes).
All functions return dicts with `ok` and, on failure, `error`; they do not raise.

- `predict_stage1(row)` -> `probs[4]`, `lo[4]`, `hi[4]` (facade: Venn-Abers interval; legacy: p +/- 2 ensemble std), `sets[4]=[has0,has1]`,
  `abstain[4]`, optional `prevalence[4]`, `strength{point,lo,hi}`, `ood{process_fault,unfamiliar_style,p_ood,p_context}`, `oem{valid,profile,violations}`, `source`.
  Legacy path applies the temperature to the MEAN logit (as the training pipeline does), fixing the old app's per-member mismatch.
- `recourse(row)` -> `candidates[{changes{param:{before,after}}, sparsity, risk_before, risk_after, risk_after_upper?, oem_valid, needle_replacement, plausible, proposed_row}]`,
  `method`, `notes`. Facade shape is passed through; legacy single counterfactual is wrapped as one candidate.
- `pareto(row, n_trials)` -> BO result (`all_Y` = [-risk, -cost, throughput], curves, `best_params`). Legacy BoTorch only; no facade equivalent yet.
- `sweep(row, param, values)` -> batch `probs/lo/hi` (facade `assets.scorer.predict` if present).
- `rag_answer(query,row)` -> verifier dict (`status, abstained, reason, answer, citations, conflicts, oem_validation, entailment_score`).
- `list_results()` -> `{tables: {stem: DataFrame}}` (facade keys `folder/stem` are reduced to `stem`).
- `oem_bounds(row)`, `oem_validate(row)` use `OEMLimitValidator` directly (rails, defaults).
- Telemetry: `telemetry_samples/seam/stitch_labels`, `score_telemetry(seq[L,4])` (TCN + causal normaliser, seam score and prefix scores).
- Vision: `vision_samples`, `analyse_image(path)` (StitchingNet probs + Grad-CAM, YOLO11-s boxes, Dinomaly map; each optional, failures reported per layer).

## Known fallbacks / placeholders
- Telemetry and image scores are shown beside, not fused into, the tabular risk (fusion stacker is not wired; ledger shows no demonstrated gain).
- Ledger oracle ceiling (0.208, CI 0.178 to 0.242, per-head 0.410 / 0.210 / 0.047 / 0.163, prior Brier) is a constant from the engineer audit, used only when
  result tables have no oracle column; result CSVs have no CI columns, so no error bars yet (code reads `*pr_auc*_lo/_hi` if added).
- Pareto/BO uses the raw (uncalibrated) surrogate; labelled in the UI.
- Built-in telemetry and images are generated samples; labelled.
