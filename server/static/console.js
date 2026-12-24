/* MediGuard-AI Clinical Console — Zero-build vanilla JS (XSS-safe DOM builders) */
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ACTION_NAMES = ["IGNORE", "VERIFY", "ALERT"];
  const ACTION_TAG_CLS = ["tag-ignore", "tag-verify", "tag-alert"];
  const ACTION_COLORS = ["#22C55E", "#F59E0B", "#EF4444"];
  const EPISODE_MAX = 60;

  const state = {
    snap: null,
    busy: false,
    playTimer: null,
    manualAction: "VERIFY",
    hoverStep: null,
    lockedStep: null,
  };

  const $ = (id) => document.getElementById(id);

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function domEl(tag, cls = "", text = null) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== null && text !== undefined) el.textContent = String(text);
    return el;
  }

  function fmtSigned(v, prec = 0) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "--";
    const s = n >= 0 ? "+" : "";
    return `${s}${n.toFixed(prec)}`;
  }

  function fmtPad2(n) {
    return String(Math.max(0, Number(n) || 0)).padStart(2, "0");
  }

  function activeCursorStep() {
    if (state.hoverStep !== null) return state.hoverStep;
    return state.lockedStep;
  }

  function stopPlayback() {
    if (state.playTimer !== null) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    const btn = $("btn-play");
    btn.textContent = "Play";
    btn.classList.remove("btn-active-play");
  }

  function startPlayback() {
    if (!state.snap || state.snap.done) return;
    if (state.snap.agent_mode === "Groq LLM" || state.snap.agent_mode === "Manual") return;
    stopPlayback();
    const btn = $("btn-play");
    btn.textContent = "Pause";
    btn.classList.add("btn-active-play");
    state.playTimer = setInterval(async () => {
      if (state.busy) return;
      if (!state.snap || state.snap.done) {
        stopPlayback();
        return;
      }
      await apiStep(1);
    }, 150);
  }

  function getManualTriage() {
    return [
      Number($("man-p0").value),
      Number($("man-p1").value),
      Number($("man-p2").value),
      Number($("man-p3").value),
    ];
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`HTTP ${res.status}: ${txt.slice(0, 120)}`);
    }
    return res.json();
  }

  function showError(msg) {
    const banner = $("inline-notice");
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }

  async function apiReset(overrides = {}) {
    stopPlayback();
    if (state.busy) return;
    state.busy = true;
    state.hoverStep = null;
    state.lockedStep = null;
    syncButtons();
    try {
      const payload = {
        task: overrides.task ?? $("sel-task").value,
        agent_mode: overrides.agent_mode ?? $("sel-agent").value,
        seed: overrides.seed ?? (Number($("inp-seed").value) || 30000),
        randomize: overrides.randomize ?? $("chk-rand").checked,
      };
      $("sel-task").value = payload.task;
      $("sel-agent").value = payload.agent_mode;
      $("inp-seed").value = String(payload.seed);
      $("chk-rand").checked = Boolean(payload.randomize);

      const snap = await postJson("/api/ui/reset", payload);
      state.snap = snap;
      renderAll();
    } catch (err) {
      showError(`Reset failed: ${err.message}`);
    } finally {
      state.busy = false;
      syncButtons();
    }
  }

  async function apiStep(steps = 1) {
    if (state.busy || !state.snap || state.snap.done) return;
    state.busy = true;
    syncButtons();
    try {
      const snap = await postJson("/api/ui/step", {
        steps,
        manual_action: state.manualAction,
        manual_triage: getManualTriage(),
      });
      state.snap = snap;
      if (snap.done) stopPlayback();
      renderAll();
    } catch (err) {
      stopPlayback();
      showError(`Step failed: ${err.message}`);
    } finally {
      state.busy = false;
      syncButtons();
    }
  }

  async function apiRunFull() {
    stopPlayback();
    if (state.busy || !state.snap || state.snap.done) return;
    state.busy = true;
    syncButtons();
    try {
      const snap = await postJson("/api/ui/run", {
        manual_action: state.manualAction,
        manual_triage: getManualTriage(),
      });
      state.snap = snap;
      renderAll();
    } catch (err) {
      showError(`Run failed: ${err.message}`);
    } finally {
      state.busy = false;
      syncButtons();
    }
  }

  function syncButtons() {
    const snap = state.snap;
    const mode = $("sel-agent").value;
    const task = $("sel-task").value;
    const isManual = mode === "Manual";
    const isLlm = mode === "Groq LLM";
    const done = snap ? Boolean(snap.done) : true;

    $("manual-bar").classList.toggle("hidden", !isManual);
    $("manual-single").classList.toggle("hidden", !isManual || task === "triage");
    $("manual-triage").classList.toggle("hidden", !isManual || task !== "triage");

    $("btn-reset").disabled = state.busy && !state.playTimer;
    $("btn-step").disabled = !snap || done || (state.busy && !state.playTimer);
    $("btn-step10").disabled = !snap || done || isLlm || state.busy;
    $("btn-play").disabled = !snap || done || isLlm || isManual;
    $("btn-run").disabled = !snap || done || isLlm || isManual || state.busy;
  }

  function makeActionTag(code, labelPrefix = "") {
    if (code === null || code === undefined) {
      return domEl("span", "action-tag action-tag-sm tag-idle", "--");
    }
    const c = Math.max(0, Math.min(2, Number(code)));
    const cls = labelPrefix
      ? `action-tag action-tag-sm ${ACTION_TAG_CLS[c]}`
      : `action-tag ${ACTION_TAG_CLS[c]}`;
    const txt = labelPrefix ? `${labelPrefix}:${ACTION_NAMES[c]}` : ACTION_NAMES[c];
    return domEl("span", cls, txt);
  }

  function renderHeader(snap) {
    $("hdr-task").textContent = snap.task;
    $("hdr-step").textContent = `${fmtPad2(snap.step)}/${snap.episode_length}`;
    $("hdr-agent").textContent = snap.agent_mode;
    $("hdr-lat").textContent =
      snap.last_latency_ms !== null && snap.last_latency_ms !== undefined
        ? `${snap.last_latency_ms.toFixed(1)} ms`
        : "--";
  }

  function renderNumerics(snap) {
    const p = snap.current[0];
    if (!p) return;
    $("v-hr").textContent = `${Math.round(p.hr)}`;
    $("d-hr").textContent = `${fmtSigned(p.d_hr, 0)} vs ${Math.round(p.med_hr)}`;

    $("v-bp").textContent = `${Math.round(p.sbp)}/${Math.round(p.dbp)}`;
    $("d-bp").textContent = `${fmtSigned(p.d_sbp, 0)}/${fmtSigned(p.d_dbp, 0)} vs ${Math.round(p.med_sbp)}`;

    $("v-spo2").textContent = `${p.spo2.toFixed(1)}`;
    $("d-spo2").textContent = `${fmtSigned(p.d_spo2, 1)} vs ${p.med_spo2.toFixed(1)}`;

    $("v-rr").textContent = `${Math.round(p.rr)}`;
    $("d-rr").textContent = `${fmtSigned(p.d_rr, 0)} /min`;

    $("v-temp").textContent = `${p.temp.toFixed(1)}`;
    $("d-temp").textContent = `${fmtSigned(p.d_temp, 1)} C`;

    $("v-act").textContent = p.activity_name;
    $("d-bdelta").textContent = `delta ${p.baseline_delta.toFixed(3)}`;
  }

  function computeRange(values, floorMin, ceilMax, minSpan, padFrac = 0.14, hardCeil = null) {
    let lo = floorMin;
    let hi = ceilMax;
    if (values.length) {
      const dMin = Math.min(...values);
      const dMax = Math.max(...values);
      lo = Math.min(floorMin, dMin);
      hi = Math.max(ceilMax, dMax);
      const span = Math.max(minSpan, hi - lo);
      lo = Math.min(lo, dMin - span * padFrac);
      hi = Math.max(hi, dMax + span * padFrac);
    }
    if (hardCeil !== null) hi = Math.min(hardCeil, hi);
    return [lo, hi];
  }

  function buildSingleWaveformSvg(snap) {
    const box = $("waveform-stack");
    const rect = box.getBoundingClientRect();
    const W = Math.max(460, Math.round(rect.width - 12 || 820));
    const H = Math.max(250, Math.round(rect.height - 10 || 408));
    const padL = 48;
    const padR = 14;
    const plotW = W - padL - padR;

    const series = snap.series || [];
    const maxStep = snap.episode_length || EPISODE_MAX;
    const xOf = (s) => padL + (s / maxStep) * plotW;

    const topPad = 10;
    const axisBand = 20;
    const alarmH = 16;
    const gap = 14;
    const usable = H - topPad - axisBand - alarmH - 3 * gap;
    const trackH = Math.max(54, Math.floor(usable / 3));
    const alarmY = topPad + 3 * trackH + 3 * gap;
    const axisY = alarmY + alarmH + 14;

    const tracks = [
      {
        label: "HR",
        unit: "bpm",
        valKey: "hr",
        medKey: "med_hr",
        color: "#22C55E",
        band: [60, 100],
        yBase: [50, 130],
        minSpan: 50,
        hardCeil: null,
        prec: 0,
        y0: topPad,
        y1: topPad + trackH,
      },
      {
        label: "SpO2",
        unit: "%",
        valKey: "spo2",
        medKey: "med_spo2",
        color: "#06B6D4",
        band: [95, 100],
        yBase: [84, 100],
        minSpan: 12,
        hardCeil: 100,
        prec: 1,
        y0: topPad + trackH + gap,
        y1: topPad + 2 * trackH + gap,
      },
      {
        label: "SysBP",
        unit: "mmHg",
        valKey: "sbp",
        medKey: "med_sbp",
        color: "#F59E0B",
        band: [90, 120],
        yBase: [80, 180],
        minSpan: 60,
        hardCeil: null,
        prec: 0,
        y0: topPad + 2 * (trackH + gap),
        y1: topPad + 3 * trackH + 2 * gap,
      },
    ];

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "wave-svg",
      role: "img",
      "aria-label": "Synchronized clinical vital waveforms",
    });

    // Vertical step gridlines drawn cleanly inside tracks (not gutters)
    const gridG = svgEl("g");
    for (let st = 0; st <= maxStep; st += 10) {
      const xx = xOf(st);
      const t = svgEl("text", {
        x: xx, y: axisY, "text-anchor": st === 0 ? "start" : st === maxStep ? "end" : "middle",
        fill: "#9CA6B0", "font-size": 10, "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      t.textContent = String(st);
      gridG.appendChild(t);
    }
    svg.appendChild(gridG);

    const trackScales = [];
    for (const tr of tracks) {
      const vals = series.map((s) => s.patients[0][tr.valKey]);
      const meds = series.map((s) => s.patients[0][tr.medKey]);
      const [lo, hi] = computeRange(vals.concat(meds), tr.yBase[0], tr.yBase[1], tr.minSpan, 0.12, tr.hardCeil);
      const clampY = (v) => tr.y1 - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (tr.y1 - tr.y0);
      trackScales.push({ tr, lo, hi, clampY });

      // Track background frame
      svg.appendChild(
        svgEl("rect", {
          x: padL, y: tr.y0, width: plotW, height: tr.y1 - tr.y0,
          fill: "#0B0E10", stroke: "#22282E", "stroke-width": 1,
        })
      );

      // Normal physiological reference band
      const bTop = clampY(tr.band[1]);
      const bBot = clampY(tr.band[0]);
      if (bBot > bTop) {
        svg.appendChild(
          svgEl("rect", {
            x: padL + 1, y: bTop, width: plotW - 2, height: bBot - bTop,
            fill: tr.color, "fill-opacity": 0.06,
          })
        );
      }

      // Clipped vertical step gridlines & alarm priority markers inside track
      for (let st = 10; st < maxStep; st += 10) {
        const xx = xOf(st);
        svg.appendChild(
          svgEl("line", {
            x1: xx, y1: tr.y0 + 1, x2: xx, y2: tr.y1 - 1,
            stroke: "#1B2127", "stroke-width": 1,
          })
        );
      }
      for (const pt of series) {
        if (pt.action === 1 || pt.action === 2) {
          const xx = xOf(pt.step);
          const col = pt.action === 2 ? "#EF4444" : "#F59E0B";
          const attrs = {
            x1: xx, y1: tr.y0 + 1, x2: xx, y2: tr.y1 - 1,
            stroke: col, "stroke-width": pt.action === 2 ? 1.1 : 0.9,
            "stroke-opacity": pt.action === 2 ? 0.34 : 0.28,
          };
          if (pt.action === 1) attrs["stroke-dasharray"] = "3 3";
          svg.appendChild(svgEl("line", attrs));
        }
      }

      // 3 clinical y-axis ticks offset inside top/bottom edges to eliminate inter-track collisions
      const ticks = [
        { val: hi, dy: 9 },
        { val: (hi + lo) / 2, dy: 3.5 },
        { val: lo, dy: -2 },
      ];
      for (const tk of ticks) {
        const yy = clampY(tk.val);
        svg.appendChild(
          svgEl("line", {
            x1: padL, y1: yy, x2: W - padR, y2: yy,
            stroke: "#181E24", "stroke-width": 1,
          })
        );
        const lbl = svgEl("text", {
          x: padL - 6, y: yy + tk.dy, "text-anchor": "end",
          fill: "#9CA6B0", "font-size": 10, "font-family": "IBM Plex Mono, ui-monospace, monospace",
        });
        lbl.textContent = tk.val.toFixed(tr.prec);
        svg.appendChild(lbl);
      }

      // Dashed causal rolling median baseline
      if (series.length >= 2) {
        const medPts = series.map((pt) => `${xOf(pt.step).toFixed(1)},${clampY(pt.patients[0][tr.medKey]).toFixed(1)}`).join(" ");
        svg.appendChild(
          svgEl("polyline", {
            fill: "none", stroke: tr.color, "stroke-opacity": 0.48,
            "stroke-width": 1.15, "stroke-dasharray": "4 3", points: medPts,
          })
        );
        const valPts = series.map((pt) => `${xOf(pt.step).toFixed(1)},${clampY(pt.patients[0][tr.valKey]).toFixed(1)}`).join(" ");
        svg.appendChild(
          svgEl("polyline", {
            fill: "none", stroke: tr.color, "stroke-width": 1.8, points: valPts,
          })
        );
      }
      if (series.length >= 1) {
        const last = series[series.length - 1];
        svg.appendChild(
          svgEl("circle", {
            cx: xOf(last.step), cy: clampY(last.patients[0][tr.valKey]),
            r: 2.8, fill: tr.color,
          })
        );
      }

      // Draw channel tag above waveforms with opaque backing so traces never cross text.
      // Place SpO2 tag at bottom-left where healthy values stay clear of the ceiling.
      const tagBottom = tr.label === "SpO2";
      const tagText = `${tr.label} (${tr.unit})`;
      const tagW = tagText.length * 6.3 + 8;
      const tagY = tagBottom ? tr.y1 - 16 : tr.y0 + 3;
      svg.appendChild(
        svgEl("rect", {
          x: padL + 4, y: tagY, width: tagW, height: 13, rx: 2,
          fill: "#0B0E10", "fill-opacity": 0.90,
        })
      );
      const tag = svgEl("text", {
        x: padL + 8, y: tagY + 10,
        fill: tr.color, "font-size": 10, "font-weight": 600,
        "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      tag.textContent = tagText;
      svg.appendChild(tag);
    }

    // Bottom dedicated Alarm Priority Strip
    svg.appendChild(
      svgEl("rect", {
        x: padL, y: alarmY, width: plotW, height: alarmH,
        fill: "#0B0E10", stroke: "#22282E", "stroke-width": 1,
      })
    );
    const alLbl = svgEl("text", {
      x: padL - 6, y: alarmY + alarmH - 4, "text-anchor": "end",
      fill: "#9CA6B0", "font-size": 9.5, "font-family": "IBM Plex Mono, ui-monospace, monospace",
    });
    alLbl.textContent = "ALM";
    svg.appendChild(alLbl);

    const cellW = Math.max(4, plotW / maxStep - 1.5);
    const clipLeft = padL + 1;
    const clipRight = W - padR - 1;
    for (const pt of series) {
      if (pt.action === null || pt.action === undefined || pt.step === 0) continue;
      const rawX = xOf(pt.step) - cellW / 2;
      const x0 = Math.max(clipLeft, rawX);
      const x1 = Math.min(clipRight, rawX + cellW);
      if (x1 <= x0) continue;
      const col = pt.action === 2 ? "#EF4444" : pt.action === 1 ? "#F59E0B" : "#1F4D31";
      svg.appendChild(
        svgEl("rect", {
          x: x0, y: alarmY + 2, width: x1 - x0, height: alarmH - 4,
          fill: col, "fill-opacity": pt.action === 0 ? 0.65 : 0.92,
        })
      );
    }

    // Synchronized vertical hover/lock cursor layer
    const cursorG = svgEl("g", { class: "cursor-layer", "pointer-events": "none" });
    const cursorLine = svgEl("line", {
      x1: 0, y1: topPad, x2: 0, y2: alarmY + alarmH,
      stroke: "#ECEFF2", "stroke-width": 1, "stroke-opacity": 0.78,
    });
    cursorG.appendChild(cursorLine);
    const cursorDots = trackScales.map(({ tr }) => {
      const c = svgEl("circle", { cx: 0, cy: 0, r: 3.6, fill: "#090B0C", stroke: tr.color, "stroke-width": 2 });
      cursorG.appendChild(c);
      return c;
    });
    svg.appendChild(cursorG);

    function applyCursor(stepVal) {
      const bar = $("wave-cursor-bar");
      if (stepVal === null || !series.length) {
        cursorG.setAttribute("visibility", "hidden");
        bar.classList.remove("locked");
        bar.textContent = "Hover waveform to scrub steps 0–60. Click to lock cursor.";
        return;
      }
      const pt = series.find((p) => p.step === stepVal) || series[series.length - 1];
      const xx = xOf(pt.step);
      cursorG.setAttribute("visibility", "visible");
      cursorLine.setAttribute("x1", xx);
      cursorLine.setAttribute("x2", xx);
      trackScales.forEach(({ tr, clampY }, idx) => {
        cursorDots[idx].setAttribute("cx", xx);
        cursorDots[idx].setAttribute("cy", clampY(pt.patients[0][tr.valKey]));
      });
      const p0 = pt.patients[0];
      const actTxt = pt.action === null || pt.action === undefined ? "INIT" : ACTION_NAMES[pt.action];
      const lockTxt = state.lockedStep !== null && state.hoverStep === null ? "[LOCKED] " : "";
      bar.classList.toggle("locked", state.lockedStep !== null || state.hoverStep !== null);
      bar.textContent =
        `${lockTxt}STEP ${fmtPad2(pt.step)} · ${p0.activity_name} · ` +
        `HR ${Math.round(p0.hr)} (${fmtSigned(p0.d_hr, 0)}) · ` +
        `SpO2 ${p0.spo2.toFixed(1)} (${fmtSigned(p0.d_spo2, 1)}) · ` +
        `SysBP ${Math.round(p0.sbp)} (${fmtSigned(p0.d_sbp, 0)}) · ${actTxt}`;
    }

    function stepFromPointer(evt) {
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const clamped = Math.max(padL, Math.min(W - padR, relX));
      const approx = Math.round(((clamped - padL) / plotW) * maxStep);
      return Math.max(0, Math.min(series.length - 1, approx));
    }

    svg.addEventListener("mousemove", (evt) => {
      state.hoverStep = stepFromPointer(evt);
      applyCursor(activeCursorStep());
      syncEventHighlight();
    });
    svg.addEventListener("mouseleave", () => {
      state.hoverStep = null;
      applyCursor(activeCursorStep());
      syncEventHighlight();
    });
    svg.addEventListener("click", (evt) => {
      const st = stepFromPointer(evt);
      state.lockedStep = state.lockedStep === st ? null : st;
      applyCursor(activeCursorStep());
      syncEventHighlight(true);
    });

    applyCursor(activeCursorStep());
    return svg;
  }

  function buildSparkline(values, maxY) {
    const W = 78;
    const H = 22;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "spark-svg" });
    svg.appendChild(
      svgEl("line", { x1: 0, y1: H - 1, x2: W, y2: H - 1, stroke: "#22282E", "stroke-width": 1 })
    );
    if (!values.length) return svg;
    const xStep = values.length > 1 ? (W - 2) / (values.length - 1) : 0;
    const yOf = (v) => H - 2 - (Math.min(maxY, Math.max(0, v)) / maxY) * (H - 4);
    if (values.length >= 2) {
      const pts = values.map((v, i) => `${(1 + i * xStep).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { fill: "none", stroke: "#D4D8DD", "stroke-width": 1.3, points: pts }));
    }
    const last = values[values.length - 1];
    svg.appendChild(
      svgEl("circle", { cx: 1 + (values.length - 1) * xStep, cy: yOf(last), r: 1.8, fill: "#D4D8DD" })
    );
    return svg;
  }

  function renderWardTable(snap) {
    const tbody = $("ward-tbody");
    tbody.replaceChildren();
    const series = snap.series || [];
    const maxDelta = Math.max(0.25, ...series.flatMap((s) => s.patients.map((p) => p.baseline_delta)));

    snap.current.forEach((p, idx) => {
      const tr = domEl("tr");
      tr.appendChild(domEl("td", "bed-id mono", p.id));
      tr.appendChild(domEl("td", "bed-act", p.activity_name));

      const hrTd = domEl("td", "mono c-hr");
      hrTd.append(document.createTextNode(`${Math.round(p.hr)}`));
      hrTd.appendChild(domEl("span", "cell-dlt", fmtSigned(p.d_hr, 0)));
      tr.appendChild(hrTd);

      const spTd = domEl("td", "mono c-spo2");
      spTd.append(document.createTextNode(`${p.spo2.toFixed(1)}`));
      spTd.appendChild(domEl("span", "cell-dlt", fmtSigned(p.d_spo2, 1)));
      tr.appendChild(spTd);

      const bpTd = domEl("td", "mono c-bp");
      bpTd.append(document.createTextNode(`${Math.round(p.sbp)}/${Math.round(p.dbp)}`));
      bpTd.appendChild(domEl("span", "cell-dlt", `${fmtSigned(p.d_sbp, 0)}/${fmtSigned(p.d_dbp, 0)}`));
      tr.appendChild(bpTd);

      const rrTd = domEl("td", "mono c-silver");
      rrTd.append(document.createTextNode(`${Math.round(p.rr)}`));
      rrTd.appendChild(domEl("span", "cell-dlt", fmtSigned(p.d_rr, 0)));
      tr.appendChild(rrTd);

      const tmTd = domEl("td", "mono c-silver");
      tmTd.append(document.createTextNode(`${p.temp.toFixed(1)}`));
      tmTd.appendChild(domEl("span", "cell-dlt", fmtSigned(p.d_temp, 1)));
      tr.appendChild(tmTd);

      tr.appendChild(domEl("td", "mono", p.baseline_delta.toFixed(3)));

      const spkTd = domEl("td");
      spkTd.appendChild(buildSparkline(series.map((s) => s.patients[idx].baseline_delta), maxDelta));
      tr.appendChild(spkTd);

      const actTd = domEl("td");
      const bedAct = Array.isArray(snap.last_action) ? snap.last_action[idx] : null;
      actTd.appendChild(makeActionTag(bedAct));
      tr.appendChild(actTd);

      tbody.appendChild(tr);
    });
  }

  function buildTriageTimelineSvg(snap) {
    const box = $("triage-timeline");
    const rect = box.getBoundingClientRect();
    const W = Math.max(460, Math.round(rect.width - 12 || 820));
    const H = Math.max(220, Math.round(rect.height - 10 || 300));
    const padL = 48;
    const padR = 14;
    const plotW = W - padL - padR;
    const maxStep = snap.episode_length || EPISODE_MAX;
    const series = snap.series || [];
    const xOf = (s) => padL + (s / maxStep) * plotW;

    const rawMax = Math.max(0.18, ...series.flatMap((s) => s.patients.map((p) => p.baseline_delta)));
    const maxDelta = Math.ceil(rawMax * 20) / 20;
    const midDelta = maxDelta / 2;

    const laneGap = 9;
    const topPad = 10;
    const botAxis = 22;
    const laneH = Math.max(36, Math.floor((H - topPad - botAxis - 3 * laneGap) / 4));

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "wave-svg",
      role: "img",
      "aria-label": "4-bed causal deviation and alarm timeline",
    });

    for (let st = 0; st <= maxStep; st += 10) {
      const xx = xOf(st);
      svg.appendChild(
        svgEl("line", { x1: xx, y1: topPad, x2: xx, y2: topPad + 4 * laneH + 3 * laneGap, stroke: "#1B2127", "stroke-width": 1 })
      );
      const t = svgEl("text", {
        x: xx, y: topPad + 4 * laneH + 3 * laneGap + 15, "text-anchor": st === 0 ? "start" : st === maxStep ? "end" : "middle",
        fill: "#9CA6B0", "font-size": 10, "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      t.textContent = String(st);
      svg.appendChild(t);
    }

    const dotLayers = [];
    const laneMeta = [];
    for (let b = 0; b < 4; b++) {
      const y0 = topPad + b * (laneH + laneGap);
      const y1 = y0 + laneH;
      const yOf = (d) => y1 - 4 - (Math.min(maxDelta, Math.max(0, d)) / maxDelta) * (laneH - 8);
      laneMeta.push({ y0, y1, yOf });

      svg.appendChild(
        svgEl("rect", { x: padL, y: y0, width: plotW, height: laneH, fill: "#0B0E10", stroke: "#22282E", "stroke-width": 1 })
      );

      // Dashed midpoint reference line with explicit numeric scale ticks
      const yMid = yOf(midDelta);
      svg.appendChild(
        svgEl("line", { x1: padL, y1: yMid, x2: W - padR, y2: yMid, stroke: "#283038", "stroke-width": 1, "stroke-dasharray": "3 3" })
      );

      const lbl = svgEl("text", {
        x: padL - 10, y: y0 + laneH / 2 + 4, "text-anchor": "end",
        fill: "#ECEFF2", "font-size": 11, "font-weight": 600,
        "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      lbl.textContent = `P${b}`;
      svg.appendChild(lbl);

      const hiLbl = svgEl("text", {
        x: padL + 6, y: y0 + 11, "text-anchor": "start",
        fill: "#9CA6B0", "font-size": 9, "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      hiLbl.textContent = maxDelta.toFixed(2);
      svg.appendChild(hiLbl);

      const midLbl = svgEl("text", {
        x: W - padR - 5, y: yMid - 3, "text-anchor": "end",
        fill: "#9CA6B0", "font-size": 9, "font-family": "IBM Plex Mono, ui-monospace, monospace",
      });
      midLbl.textContent = midDelta.toFixed(2);
      svg.appendChild(midLbl);

      // Vertical alarm ticks inside lane
      for (const pt of series) {
        if (!Array.isArray(pt.action)) continue;
        const a = pt.action[b];
        if (a === 1 || a === 2) {
          const xx = xOf(pt.step);
          svg.appendChild(
            svgEl("line", {
              x1: xx, y1: y0 + 1, x2: xx, y2: y1 - 1,
              stroke: a === 2 ? "#EF4444" : "#F59E0B",
              "stroke-width": a === 2 ? 1.4 : 1.0,
              "stroke-opacity": 0.45,
            })
          );
        }
      }

      if (series.length >= 2) {
        const pts = series.map((pt) => `${xOf(pt.step).toFixed(1)},${yOf(pt.patients[b].baseline_delta).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("polyline", { fill: "none", stroke: "#D4D8DD", "stroke-width": 1.6, points: pts }));
      }
      if (series.length >= 1) {
        const last = series[series.length - 1];
        svg.appendChild(
          svgEl("circle", { cx: xOf(last.step), cy: yOf(last.patients[b].baseline_delta), r: 2.4, fill: "#D4D8DD" })
        );
      }
    }

    const cursorG = svgEl("g", { "pointer-events": "none" });
    const cursorLine = svgEl("line", {
      x1: 0, y1: topPad, x2: 0, y2: topPad + 4 * laneH + 3 * laneGap,
      stroke: "#ECEFF2", "stroke-width": 1, "stroke-opacity": 0.78,
    });
    cursorG.appendChild(cursorLine);
    for (let b = 0; b < 4; b++) {
      const c = svgEl("circle", { cx: 0, cy: 0, r: 3.4, fill: "#090B0C", stroke: "#D4D8DD", "stroke-width": 2 });
      cursorG.appendChild(c);
      dotLayers.push(c);
    }
    svg.appendChild(cursorG);

    function applyCursor(stepVal) {
      const bar = $("triage-cursor-bar");
      if (stepVal === null || !series.length) {
        cursorG.setAttribute("visibility", "hidden");
        bar.classList.remove("locked");
        bar.textContent = "Hover timeline to inspect all 4 beds at any step. Click to lock cursor.";
        return;
      }
      const pt = series.find((p) => p.step === stepVal) || series[series.length - 1];
      const xx = xOf(pt.step);
      cursorG.setAttribute("visibility", "visible");
      cursorLine.setAttribute("x1", xx);
      cursorLine.setAttribute("x2", xx);
      const summaryParts = [];
      for (let b = 0; b < 4; b++) {
        const pb = pt.patients[b];
        dotLayers[b].setAttribute("cx", xx);
        dotLayers[b].setAttribute("cy", laneMeta[b].yOf(pb.baseline_delta));
        const act = Array.isArray(pt.action) ? ACTION_NAMES[pt.action[b]][0] : "-";
        summaryParts.push(`P${b}:${pb.baseline_delta.toFixed(2)}(${act})`);
      }
      const lockTxt = state.lockedStep !== null && state.hoverStep === null ? "[LOCKED] " : "";
      bar.classList.toggle("locked", state.lockedStep !== null || state.hoverStep !== null);
      bar.textContent = `${lockTxt}STEP ${fmtPad2(pt.step)} · ${summaryParts.join(" · ")}`;
    }

    function stepFromPointer(evt) {
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const clamped = Math.max(padL, Math.min(W - padR, relX));
      const approx = Math.round(((clamped - padL) / plotW) * maxStep);
      return Math.max(0, Math.min(series.length - 1, approx));
    }

    svg.addEventListener("mousemove", (evt) => {
      state.hoverStep = stepFromPointer(evt);
      applyCursor(activeCursorStep());
      syncEventHighlight();
    });
    svg.addEventListener("mouseleave", () => {
      state.hoverStep = null;
      applyCursor(activeCursorStep());
      syncEventHighlight();
    });
    svg.addEventListener("click", (evt) => {
      const st = stepFromPointer(evt);
      state.lockedStep = state.lockedStep === st ? null : st;
      applyCursor(activeCursorStep());
      syncEventHighlight(true);
    });

    applyCursor(activeCursorStep());
    return svg;
  }

  function renderDecision(snap) {
    $("dec-lat").textContent =
      snap.last_latency_ms !== null && snap.last_latency_ms !== undefined
        ? `${snap.last_latency_ms.toFixed(1)} ms`
        : "-- ms";

    const notice = $("inline-notice");
    if (snap.notice) {
      notice.textContent = snap.notice;
      notice.classList.remove("hidden");
    } else {
      notice.textContent = "";
      notice.classList.add("hidden");
    }

    const actionArea = $("dec-action-area");
    actionArea.replaceChildren();
    if (Array.isArray(snap.last_action)) {
      snap.last_action.forEach((a, i) => actionArea.appendChild(makeActionTag(a, `P${i}`)));
    } else if (snap.last_action !== null && snap.last_action !== undefined) {
      actionArea.appendChild(makeActionTag(snap.last_action));
    } else {
      actionArea.appendChild(domEl("span", "action-tag tag-idle", "READY"));
    }

    $("dec-reason").textContent =
      snap.last_reason ||
      (snap.step === 0
        ? "Episode initialized on step 0. Advance to inspect policy decisions."
        : "");

    const probArea = $("prob-area");
    probArea.replaceChildren();
    if (snap.last_probs && Array.isArray(snap.last_probs)) {
      if (snap.task === "triage" && Array.isArray(snap.last_probs[0])) {
        snap.last_probs.forEach((row, i) => {
          const r = domEl("div", "triage-prob-row mono");
          r.appendChild(domEl("span", "bed-id", `P${i}`));
          row.forEach((val, k) => {
            const pct = Math.max(0, Math.min(100, Number(val) * 100));
            const cell = domEl("div", "tp-cell");
            cell.appendChild(domEl("span", "prob-lbl", ACTION_NAMES[k][0]));
            const trk = domEl("span", "tp-track");
            const fill = domEl("span", "tp-fill");
            fill.style.width = `${pct.toFixed(1)}%`;
            fill.style.background = ACTION_COLORS[k];
            trk.appendChild(fill);
            cell.appendChild(trk);
            cell.appendChild(domEl("span", "prob-pct", `${pct.toFixed(0)}%`));
            r.appendChild(cell);
          });
          probArea.appendChild(r);
        });
      } else {
        snap.last_probs.forEach((val, k) => {
          const pct = Math.max(0, Math.min(100, Number(val) * 100));
          const row = domEl("div", "prob-row mono");
          row.appendChild(domEl("span", "prob-lbl", ACTION_NAMES[k]));
          const trk = domEl("span", "prob-track");
          const fill = domEl("span", "prob-fill");
          fill.style.width = `${pct.toFixed(1)}%`;
          fill.style.background = ACTION_COLORS[k];
          trk.appendChild(fill);
          row.appendChild(trk);
          row.appendChild(domEl("span", "prob-pct", `${pct.toFixed(1)}%`));
          probArea.appendChild(row);
        });
      }
    }
  }

  function renderMetrics(snap) {
    $("ep-status").textContent = snap.done ? "complete" : snap.step === 0 ? "ready" : "active";
    $("m-step-r").textContent =
      snap.last_reward !== null && snap.last_reward !== undefined ? snap.last_reward.toFixed(3) : "--";
    $("m-mean-r").textContent =
      snap.mean_reward !== null && snap.mean_reward !== undefined ? snap.mean_reward.toFixed(3) : "--";
    const m = snap.metrics;
    $("m-score").textContent = m && m.score !== undefined ? Number(m.score).toFixed(4) : "--";

    const grid = $("submetric-grid");
    grid.replaceChildren();
    let pairs = [];
    if (m) {
      if (snap.task === "suppression") {
        pairs = [
          ["F1", Number(m.f1).toFixed(3)],
          ["Sensitivity", Number(m.sensitivity).toFixed(3)],
          ["Specificity", Number(m.specificity).toFixed(3)],
          ["TP / FP / FN", `${Math.round(m.tp)}/${Math.round(m.fp)}/${Math.round(m.fn)}`],
        ];
      } else if (snap.task === "deterioration") {
        const db = m.delay_borderline !== null && m.delay_borderline !== undefined ? Number(m.delay_borderline).toFixed(1) : "--";
        const de = m.delay_emergency !== null && m.delay_emergency !== undefined ? Number(m.delay_emergency).toFixed(1) : "--";
        pairs = [
          ["Early det.", Number(m.borderline_detect).toFixed(3)],
          ["Escalate", Number(m.emergency_escalate).toFixed(3)],
          ["Delay B / E", `${db} / ${de}`],
          ["False alert", `${(Number(m.false_alarm_rate) * 100).toFixed(1)}%`],
        ];
      } else {
        pairs = [
          ["NDCG@4", Number(m.ndcg).toFixed(3)],
          ["ALERT-F1", Number(m.f1).toFixed(3)],
          ["Resp.", Number(m.responsiveness).toFixed(3)],
          ["Pen. C/H", `${Number(m.concentration_penalty).toFixed(2)}/${Number(m.hesitation_penalty).toFixed(2)}`],
        ];
      }
    } else {
      pairs = [
        ["Sub-metrics", "--"],
        ["Seed", String(snap.seed)],
      ];
    }

    for (const [k, v] of pairs) {
      const box = domEl("div", "sub-kv mono");
      box.appendChild(domEl("span", "sub-k", k));
      box.appendChild(domEl("span", "sub-v", v));
      grid.appendChild(box);
    }
  }

  function syncEventHighlight(scrollIntoView = false) {
    const active = activeCursorStep();
    const rows = $("event-list").querySelectorAll(".ev-row");
    rows.forEach((row) => {
      const st = Number(row.dataset.step);
      const hit = active !== null && st === active;
      row.classList.toggle("ev-active", hit);
      if (hit && scrollIntoView) {
        row.scrollIntoView({ block: "nearest" });
      }
    });
  }

  function renderEvents(snap) {
    const list = $("event-list");
    list.replaceChildren();
    const evs = snap.events || [];
    $("ev-count").textContent = `${evs.length} ${evs.length === 1 ? "event" : "events"}`;

    if (!evs.length) {
      list.appendChild(domEl("div", "event-empty", "No actions stepped yet."));
      return;
    }

    for (const ev of evs) {
      const row = domEl("div", "ev-row mono");
      row.dataset.step = String(ev.step);
      row.appendChild(domEl("span", "ev-step", fmtPad2(ev.step)));
      row.appendChild(domEl("span", "ev-ctx", ev.context));

      const actWrap = domEl("span");
      if (Array.isArray(ev.action)) {
        const box = domEl("span", "triage-ev-code");
        ev.action.forEach((a) => {
          const ch = domEl("span", "", ACTION_NAMES[a][0]);
          ch.style.color = ACTION_COLORS[a];
          box.appendChild(ch);
        });
        actWrap.appendChild(box);
      } else {
        actWrap.appendChild(makeActionTag(ev.action));
        actWrap.firstChild.classList.add("action-tag-sm");
      }
      row.appendChild(actWrap);

      row.appendChild(domEl("span", "ev-rwd", ev.reward.toFixed(3)));
      row.appendChild(domEl("span", "ev-ms", ev.latency_ms.toFixed(1)));

      row.addEventListener("mouseenter", () => {
        state.hoverStep = ev.step;
        rerenderWaveOnly();
        syncEventHighlight();
      });
      row.addEventListener("mouseleave", () => {
        state.hoverStep = null;
        rerenderWaveOnly();
        syncEventHighlight();
      });
      row.addEventListener("click", () => {
        state.lockedStep = state.lockedStep === ev.step ? null : ev.step;
        rerenderWaveOnly();
        syncEventHighlight();
      });
      list.appendChild(row);
    }
    syncEventHighlight();
  }

  function rerenderWaveOnly() {
    const snap = state.snap;
    if (!snap) return;
    if (snap.task === "triage") {
      const box = $("triage-timeline");
      box.replaceChildren(buildTriageTimelineSvg(snap));
    } else {
      const box = $("waveform-stack");
      box.replaceChildren(buildSingleWaveformSvg(snap));
    }
  }

  function renderAll() {
    const snap = state.snap;
    if (!snap) return;
    renderHeader(snap);

    const isTriage = snap.task === "triage";
    $("single-view").classList.toggle("hidden", isTriage);
    $("triage-view").classList.toggle("hidden", !isTriage);

    if (isTriage) {
      renderWardTable(snap);
      $("triage-timeline").replaceChildren(buildTriageTimelineSvg(snap));
    } else {
      renderNumerics(snap);
      $("waveform-stack").replaceChildren(buildSingleWaveformSvg(snap));
    }

    renderDecision(snap);
    renderMetrics(snap);
    renderEvents(snap);
    syncButtons();
  }

  function toggleRefDrawer(forceOpen = null) {
    const drawer = $("ref-drawer");
    const btn = $("btn-ref");
    const open = forceOpen === null ? drawer.classList.contains("hidden") : Boolean(forceOpen);
    drawer.classList.toggle("hidden", !open);
    btn.setAttribute("aria-expanded", String(open));
  }

  function wireEvents() {
    $("sel-task").addEventListener("change", () => apiReset());
    $("sel-agent").addEventListener("change", () => apiReset());
    $("chk-rand").addEventListener("change", () => apiReset());
    $("btn-reset").addEventListener("click", () => apiReset());
    $("btn-step").addEventListener("click", () => {
      stopPlayback();
      apiStep(1);
    });
    $("btn-step10").addEventListener("click", () => {
      stopPlayback();
      apiStep(10);
    });
    $("btn-play").addEventListener("click", () => {
      if (state.playTimer !== null) stopPlayback();
      else startPlayback();
    });
    $("btn-run").addEventListener("click", () => apiRunFull());
    $("btn-ref").addEventListener("click", () => toggleRefDrawer());
    $("btn-ref-close").addEventListener("click", () => toggleRefDrawer(false));

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.manualAction = btn.dataset.action;
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    document.addEventListener("keydown", (evt) => {
      const tag = (evt.target && evt.target.tagName) ? evt.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "select" || tag === "textarea") return;

      if (evt.key === "Escape") {
        if (!$("ref-drawer").classList.contains("hidden")) {
          toggleRefDrawer(false);
        } else if (state.lockedStep !== null) {
          state.lockedStep = null;
          rerenderWaveOnly();
          syncEventHighlight();
        }
        return;
      }
      if (evt.key === "r" || evt.key === "R") {
        evt.preventDefault();
        apiReset();
      } else if (evt.key === " ") {
        if (tag === "button") return;
        evt.preventDefault();
        stopPlayback();
        apiStep(1);
      } else if (evt.key === "p" || evt.key === "P") {
        evt.preventDefault();
        if (state.playTimer !== null) stopPlayback();
        else startPlayback();
      }
    });
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => rerenderWaveOnly(), 80);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    wireEvents();
    // Auto-initialize live deterioration episode and stream immediately so viewers
    // see clinical waveforms moving right away. Stops on any user control interaction.
    await apiReset({
      task: "deterioration",
      agent_mode: "RL Agent (PPO)",
      seed: 30000,
      randomize: true,
    });
    if (
      state.snap &&
      !state.snap.done &&
      !state.snap.notice &&
      state.snap.agent_mode !== "Groq LLM" &&
      state.snap.agent_mode !== "Manual"
    ) {
      startPlayback();
    }
  });
})();
