(() => {
  const CLASSES = ["Still", "Walk", "Bus", "Metro", "Car_Auto"];
  const MODE_COLORS = {
    Still: "#6E737B",
    Walk: "#0D8A5E",
    Bus: "#D97706",
    Metro: "#0284C7",
    Car_Auto: "#E04F16",
  };
  const MODE_SHORT = { Still: "ST", Walk: "WK", Bus: "BS", Metro: "MT", Car_Auto: "CA" };

  const MODE_GLYPHS = {
    Still: ["00111100", "01000010", "01011010", "01011010", "01000010", "00111100"],
    Walk: ["00011000", "00011000", "00111100", "01011010", "00100100", "01000010"],
    Bus: ["01111110", "11011011", "11111111", "11111111", "01100110", "01100110"],
    Metro: ["00111100", "01011010", "01111110", "01000010", "01111110", "01000010"],
    Car_Auto: ["00111100", "01000010", "11111111", "10111101", "11111111", "01100110"],
  };

  const state = {
    tripName: "trip_1_walk_car_metro.csv",
    variant: "auto_rickshaw",
    occupancy: 1,
    speed: 20,
    playing: true,
    cursorS: 0,
    board: "nano33",
    shellView: "pcb",
    selectedPart: "mcu",
    sim: null,
    overview: null,
    lastFrameTs: null,
    customCsv: null,
    customFilename: null,
  };

  const els = {
    tripSelect: document.getElementById("tripSelect"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    resetBtn: document.getElementById("resetBtn"),
    timeScrubber: document.getElementById("timeScrubber"),
    timeDisplay: document.getElementById("timeDisplay"),
    schemaBadge: document.getElementById("schemaBadge"),
    runtimeBadge: document.getElementById("runtimeBadge"),
    gpsStatusLabel: document.getElementById("gpsStatusLabel"),
    btnAuto: document.getElementById("btnAuto"),
    btnCar: document.getElementById("btnCar"),
    occRow: document.getElementById("occupancyRow"),
    occSlider: document.getElementById("occSlider"),
    occVal: document.getElementById("occVal"),
    variantFactorNote: document.getElementById("variantFactorNote"),
    dropzone: document.getElementById("phyphoxDropzone"),
    fileInput: document.getElementById("phyphoxFileInput"),
    uploadStatus: document.getElementById("uploadStatus"),
    deviceStage: document.getElementById("deviceStage"),
    boardNanoBtn: document.getElementById("boardNanoBtn"),
    boardEspBtn: document.getElementById("boardEspBtn"),
    shellPcbBtn: document.getElementById("shellPcbBtn"),
    shellCaseBtn: document.getElementById("shellCaseBtn"),
    boardNanoGroup: document.getElementById("boardNanoGroup"),
    boardEspGroup: document.getElementById("boardEspGroup"),
    wiresNanoOled: document.getElementById("wiresNanoOled"),
    wiresEspOled: document.getElementById("wiresEspOled"),
    svgPocketShell: document.getElementById("svgPocketShell"),
    shellTargetLabel: document.getElementById("shellTargetLabel"),
    hwPartTag: document.getElementById("hwPartTag"),
    hwPartDesc: document.getElementById("hwPartDesc"),
    svgNanoDieBar: document.getElementById("svgNanoDieBar"),
    svgEspDieBar: document.getElementById("svgEspDieBar"),
    svgBattFill: document.getElementById("svgBattFill"),
    svgBattText: document.getElementById("svgBattText"),
    svgLedGpsNano: document.getElementById("svgLedGpsNano"),
    svgLedGpsEsp: document.getElementById("svgLedGpsEsp"),
    shellLedGps: document.getElementById("shellLedGps"),
    svgGpsTxtNano: document.getElementById("svgGpsTxtNano"),
    svgGpsTxtEsp: document.getElementById("svgGpsTxtEsp"),
    shellGpsText: document.getElementById("shellGpsText"),
    oledCanvas: document.getElementById("oledCanvas"),
    waveCanvas: document.getElementById("waveCanvas"),
    toggleGyroTrace: document.getElementById("toggleGyroTrace"),
    routeCanvas: document.getElementById("routeCanvas"),
    routeStatusBadge: document.getElementById("routeStatusBadge"),
    legPills: document.getElementById("legPills"),
    opsBadge: document.getElementById("opsBadge"),
    probsList: document.getElementById("probsList"),
    voteSlots: document.getElementById("voteSlots"),
    smootherVerdict: document.getElementById("smootherVerdict"),
    gFlashVal: document.getElementById("gFlashVal"),
    gArenaVal: document.getElementById("gArenaVal"),
    gLatVal: document.getElementById("gLatVal"),
    gPowVal: document.getElementById("gPowVal"),
    gDutyNote: document.getElementById("gDutyNote"),
    rawTrack: document.getElementById("rawTrack"),
    smoothTrack: document.getElementById("smoothTrack"),
    gtTrack: document.getElementById("gtTrack"),
    gtTrackRow: document.getElementById("gtTrackRow"),
    tripEvalBadge: document.getElementById("tripEvalBadge"),
    segmentsTableWrap: document.getElementById("segmentsTableWrap"),
    kpiDist: document.getElementById("kpiDist"),
    kpiDistNote: document.getElementById("kpiDistNote"),
    kpiCo2: document.getElementById("kpiCo2"),
    kpiVariantNote: document.getElementById("kpiVariantNote"),
    kpiSave: document.getElementById("kpiSave"),
    kpiSavePct: document.getElementById("kpiSavePct"),
    kpiMonthly: document.getElementById("kpiMonthly"),
    cfBarActual: document.getElementById("cfBarActual"),
    cfBarMetro: document.getElementById("cfBarMetro"),
    cfBarBus: document.getElementById("cfBarBus"),
    cfValActual: document.getElementById("cfValActual"),
    cfValMetro: document.getElementById("cfValMetro"),
    cfValBus: document.getElementById("cfValBus"),
    cfNarrative: document.getElementById("cfNarrative"),
    tabLive: document.getElementById("tabLive"),
    tabBenchmarks: document.getElementById("tabBenchmarks"),
    modelCompareTable: document.getElementById("modelCompareTable"),
    crossPlacementChart: document.getElementById("crossPlacementChart"),
    confusionMatrixWrap: document.getElementById("confusionMatrixWrap"),
  };

  function getActiveWindow() {
    if (!state.sim || !state.sim.windows.length) return null;
    const wins = state.sim.windows;
    for (let i = 0; i < wins.length; i++) {
      if (state.cursorS <= wins[i].t_end_s) return wins[i];
    }
    return wins[wins.length - 1];
  }

  function updateInspector() {
    const hw = state.sim ? state.sim.hardware : { flash_kb: 9.55, arena_kb: 6.6, avg_latency_ms: 2.46, battery_hours_500mah: 154 };
    const isEsp = state.board === "esp32";
    const info = {
      mcu: {
        tag: isEsp ? "ESP32" : "MCU",
        desc: isEsp
          ? `ESP32-WROOM-32 @ 240 MHz • Flash ${hw.flash_kb}/4096 KB • Arena ${hw.arena_kb}/520 KB (M4F baseline telemetry)`
          : `nRF52840 Cortex-M4F @ 64 MHz • Flash ${hw.flash_kb}/1024 KB • Arena ${hw.arena_kb}/256 KB • ~${hw.avg_latency_ms} ms INT8`,
      },
      imu: {
        tag: "IMU",
        desc: isEsp
          ? "External LSM9DS1 / MPU6050 breakout on GPIO21 SDA / GPIO22 SCL • 50 Hz • 250-sample (5s) ring buffer"
          : "Onboard LSM9DS1 9-axis IMU • 50 Hz sampling • 250-sample (5s) orientation-invariant |a|,|g| buffer",
      },
      oled: {
        tag: "OLED",
        desc: isEsp
          ? "0.96\" SSD1306 128×64 OLED sharing GPIO21/22 I2C bus • refreshes every 2.5s hop + 12-hop smoother"
          : "0.96\" SSD1306 128×64 OLED on I2C (SDA/SCL) • displays mode, confidence, live CO₂ & LiPo hours",
      },
      battery: {
        tag: "LIPO",
        desc: `3.7V 500 mAh LiPo pouch (1.85 Wh) • Cortex-M4F baseline ~${hw.battery_hours_500mah}h continuous runtime`,
      },
    };
    const entry = info[state.selectedPart] || info.mcu;
    els.hwPartTag.textContent = entry.tag;
    els.hwPartDesc.textContent = entry.desc;

    document.querySelectorAll(".hw-part").forEach((node) => {
      node.classList.toggle("selected", node.dataset.part === state.selectedPart && state.shellView === "pcb");
    });
  }

  function applyHardwareView() {
    const isEsp = state.board === "esp32";
    const isCase = state.shellView === "case";

    els.boardNanoBtn.classList.toggle("active", !isEsp);
    els.boardEspBtn.classList.toggle("active", isEsp);
    els.shellPcbBtn.classList.toggle("active", !isCase);
    els.shellCaseBtn.classList.toggle("active", isCase);

    els.boardNanoGroup.classList.toggle("hidden", isEsp);
    els.wiresNanoOled.classList.toggle("hidden", isEsp);
    els.boardEspGroup.classList.toggle("hidden", !isEsp);
    els.wiresEspOled.classList.toggle("hidden", !isEsp);

    els.svgPocketShell.classList.toggle("hidden", !isCase);
    els.shellTargetLabel.textContent = isEsp ? "POCKET TRACKER // ESP32 DEVKIT" : "POCKET TRACKER // NANO 33 BLE";
    els.deviceStage.classList.toggle("paused", !state.playing);

    updateInspector();
  }

  function renderOled(win) {
    const ctx = els.oledCanvas.getContext("2d");
    const W = 256, H = 128;
    ctx.fillStyle = "#04070B";
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = "rgba(56, 189, 248, 0.035)";
    for (let x = 0; x < W; x += 2) ctx.fillRect(x, 0, 1, H);

    if (!win) {
      ctx.fillStyle = "#38BDF8";
      ctx.font = "bold 13px monospace";
      ctx.fillText("BOOTING INT8 TFLM...", 34, 68);
      return;
    }

    // Yellow/amber top header strip
    ctx.fillStyle = "#0F1620";
    ctx.fillRect(0, 0, W, 24);
    ctx.fillStyle = "#FBBF24";
    ctx.font = "bold 10px monospace";
    const mcuShort = state.board === "esp32" ? "CC-ESP" : "CC-M4F";
    const gpsTag = win.gps_fix ? "GPS:OK" : (win.smoothed_mode === "Metro" ? "TUNNEL" : "NO-GPS");
    ctx.fillText(`${mcuShort}  50Hz  ${gpsTag}`, 8, 15);
    ctx.fillText(`t=${state.cursorS.toFixed(0)}s`, 204, 15);

    const modeLabel = win.smoothed_mode === "Car_Auto"
      ? (state.variant === "auto_rickshaw" ? "AUTO-RICK" : "PASS. CAR")
      : win.smoothed_mode.toUpperCase();

    const glyph = MODE_GLYPHS[win.smoothed_mode] || MODE_GLYPHS.Still;
    ctx.fillStyle = "#38BDF8";
    glyph.forEach((row, ry) => {
      for (let rx = 0; rx < row.length; rx++) {
        if (row[rx] === "1") ctx.fillRect(10 + rx * 4, 34 + ry * 4, 3, 3);
      }
    });

    ctx.fillStyle = "#E0F2FE";
    ctx.font = "bold 19px monospace";
    ctx.fillText(modeLabel, 54, 51);

    ctx.fillStyle = "#7DD3FC";
    ctx.font = "11px monospace";
    ctx.fillText(`CONF ${win.confidence.toFixed(0)}%`, 54, 68);
    ctx.strokeStyle = "#0EA5E9";
    ctx.strokeRect(126, 59, 120, 8);
    ctx.fillStyle = "#38BDF8";
    ctx.fillRect(128, 61, Math.round(116 * Math.min(1, win.confidence / 100)), 4);

    ctx.strokeStyle = "#164E63";
    ctx.beginPath(); ctx.moveTo(8, 79); ctx.lineTo(W - 8, 79); ctx.stroke();

    ctx.fillStyle = "#4ADE80";
    ctx.font = "bold 14px monospace";
    ctx.fillText(`CO2: ${win.cumulative_co2_g.toFixed(1)} g`, 10, 99);

    ctx.fillStyle = "#38BDF8";
    ctx.font = "11px monospace";
    ctx.fillText(`RAW:${win.raw_mode}  ${win.power_mw.toFixed(1)}mW/${win.battery_hours_500mah.toFixed(0)}h`, 10, 118);
  }

  function renderWaveform() {
    const canvas = els.waveCanvas;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = "#0D1217";
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "#1B242E";
    ctx.lineWidth = 1;
    for (let gy = 1; gy <= 4; gy++) {
      const y = (H / 5) * gy;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    if (!state.sim || !state.sim.waveform) return;
    const wf = state.sim.waveform;
    const endT = Math.max(5.0, state.cursorS);
    const startT = Math.max(0.0, endT - 15.0);

    const ts = wf.t;
    let i0 = 0;
    while (i0 < ts.length && ts[i0] < startT) i0++;
    let i1 = i0;
    while (i1 < ts.length && ts[i1] <= endT) i1++;
    if (i1 - i0 < 2) return;

    const mapX = (t) => ((t - startT) / (endT - startT)) * W;
    const mapY = (val) => H * 0.56 - (Math.max(-22, Math.min(28, val)) / 50) * H;

    const winStartX = mapX(Math.max(startT, endT - 5.0));
    ctx.fillStyle = "rgba(56, 189, 248, 0.11)";
    ctx.fillRect(winStartX, 0, W - winStartX, H);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(winStartX, 0); ctx.lineTo(winStartX, H); ctx.stroke();
    ctx.setLineDash([]);

    const drawSeries = (arr, color, width, scale = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = i0; i < i1; i++) {
        const x = mapX(ts[i]);
        const y = mapY(arr[i] * scale);
        if (i === i0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    drawSeries(wf.ax, "rgba(244, 63, 94, 0.55)", 1.1);
    drawSeries(wf.ay, "rgba(34, 197, 94, 0.55)", 1.1);
    drawSeries(wf.az, "rgba(168, 85, 247, 0.55)", 1.1);
    if (els.toggleGyroTrace.checked && wf.g_mag) {
      drawSeries(wf.g_mag, "rgba(245, 158, 11, 0.9)", 1.5, 3.0);
    }
    drawSeries(wf.a_mag, "#38BDF8", 2.2);
  }

  function renderProbsAndSmoother(win) {
    if (!win) return;
    els.probsList.innerHTML = CLASSES.map((cls) => {
      const p = (win.probs[cls] || 0) * 100;
      const color = MODE_COLORS[cls];
      return `
        <div class="prob-row">
          <span>${cls}</span>
          <div class="prob-track"><div class="prob-fill" style="width:${p.toFixed(1)}%;background:${color}"></div></div>
          <span class="mono">${p.toFixed(1)}%</span>
        </div>`;
    }).join("");

    els.smootherVerdict.textContent = `${win.raw_mode} → ${win.smoothed_mode}`;
    els.smootherVerdict.style.color = MODE_COLORS[win.smoothed_mode] || "#181A1B";

    const votes = win.vote_history || [];
    const slotsHtml = [];
    for (let i = 0; i < 12; i++) {
      const v = votes[i];
      if (v) {
        slotsHtml.push(
          `<div class="vote-slot" style="background:${MODE_COLORS[v]};border-color:${MODE_COLORS[v]}" title="Hop -${votes.length - 1 - i}: ${v}">${MODE_SHORT[v]}</div>`
        );
      } else {
        slotsHtml.push(`<div class="vote-slot"></div>`);
      }
    }
    els.voteSlots.innerHTML = slotsHtml.join("");
  }

  function renderRouteCanvas(win) {
    const canvas = els.routeCanvas;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = "#F1EFE8";
    ctx.fillRect(0, 0, W, H);

    if (!state.sim) return;
    const wins = state.sim.windows;
    const gpsPts = wins.filter((w) => w.gps_fix && w.gps_lat !== null && w.gps_lon !== null);

    if (gpsPts.length < 2) {
      ctx.fillStyle = "#5C5F63";
      ctx.font = "12px monospace";
      ctx.fillText("Inertial-Only Recording (No GPS Coordinates)", 58, H / 2 - 6);
      ctx.fillStyle = "#0D7A67";
      ctx.fillText("Distance modeled via urban speed × segment duration", 40, H / 2 + 16);
      els.routeStatusBadge.textContent = "Inertial Speed Model";
      els.routeStatusBadge.className = "meta-chip";
      return;
    }

    let minLat = Infinity, maxLat = -Infinity, minLon = Infinity, maxLon = -Infinity;
    gpsPts.forEach((p) => {
      minLat = Math.min(minLat, p.gps_lat);
      maxLat = Math.max(maxLat, p.gps_lat);
      minLon = Math.min(minLon, p.gps_lon);
      maxLon = Math.max(maxLon, p.gps_lon);
    });
    const spanLat = Math.max(0.001, maxLat - minLat);
    const spanLon = Math.max(0.001, maxLon - minLon);
    const pad = 22;
    const proj = (lat, lon) => ({
      x: pad + ((lon - minLon) / spanLon) * (W - 2 * pad),
      y: H - pad - ((lat - minLat) / spanLat) * (H - 2 * pad),
    });

    // Transit paper coordinate grid
    ctx.strokeStyle = "#DFDAD0";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      ctx.beginPath(); ctx.moveTo((W / 4) * i, 0); ctx.lineTo((W / 4) * i, H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, (H / 4) * i); ctx.lineTo(W, (H / 4) * i); ctx.stroke();
    }

    let lastValid = null;
    let curDot = null;
    for (let i = 0; i < wins.length; i++) {
      const w = wins[i];
      if (!w.gps_fix) continue;
      const pt = proj(w.gps_lat, w.gps_lon);
      const elapsed = w.t_start_s <= state.cursorS;
      if (elapsed) curDot = { ...pt, mode: w.smoothed_mode };
      if (lastValid) {
        const jumpedGap = (w.hop - lastValid.hop) > 2;
        ctx.strokeStyle = jumpedGap ? "#0284C7" : (elapsed ? MODE_COLORS[w.smoothed_mode] : "rgba(110,115,123,0.28)");
        ctx.lineWidth = jumpedGap ? 2.2 : (elapsed ? 3.2 : 1.5);
        if (jumpedGap) ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(lastValid.x, lastValid.y); ctx.lineTo(pt.x, pt.y); ctx.stroke();
        ctx.setLineDash([]);
      }
      lastValid = { ...pt, hop: w.hop };
    }

    if (curDot) {
      ctx.fillStyle = MODE_COLORS[curDot.mode] || "#0284C7";
      ctx.beginPath(); ctx.arc(curDot.x, curDot.y, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#181A1B";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    const inTunnel = win && !win.gps_fix && win.smoothed_mode === "Metro";
    els.routeStatusBadge.textContent = inTunnel ? "Underground Metro (GPS Blackout • 34 km/h)" : "Surface GPS Active";
    els.routeStatusBadge.className = inTunnel ? "meta-chip accent" : "meta-chip teal";
  }

  function renderHardware(win) {
    if (!state.sim) return;
    const hw = state.sim.hardware;
    const lat = win ? win.latency_ms : hw.avg_latency_ms;
    const duty = win ? win.duty_cycle_pct : hw.avg_duty_cycle_pct;
    const pow = win ? win.power_mw : hw.avg_power_mw;
    const batt = win ? win.battery_hours_500mah : hw.battery_hours_500mah;

    els.opsBadge.textContent = `Ops: ${hw.ops.join(" + ")}`;
    els.gFlashVal.textContent = `${hw.flash_kb} / 100 KB`;
    els.gArenaVal.textContent = `${hw.arena_kb} / 64 KB`;
    els.gLatVal.textContent = `${lat.toFixed(2)} ms`;
    els.gPowVal.textContent = `${pow.toFixed(1)} mW`;
    els.gDutyNote.textContent = `Duty: ${duty.toFixed(3)}% per 2.5s hop • Battery est: ~${batt.toFixed(0)}h on 500 mAh LiPo`;

    // Sync 2D SVG indicators
    const diePx = Math.max(8, Math.min(48, Math.round((lat / 3.0) * 18)));
    els.svgNanoDieBar.setAttribute("width", String(diePx));
    els.svgEspDieBar.setAttribute("width", String(Math.min(52, diePx + 4)));
    els.svgBattText.textContent = `~${batt.toFixed(0)}h EST`;

    const gpsOk = win ? Boolean(win.gps_fix) : true;
    const gpsFill = gpsOk ? "#0D8A5E" : "#E04F16";
    const gpsWord = gpsOk ? "GPS" : "NO GPS";
    [els.svgLedGpsNano, els.svgLedGpsEsp, els.shellLedGps].forEach((dot) => dot.setAttribute("fill", gpsFill));
    [els.svgGpsTxtNano, els.svgGpsTxtEsp, els.shellGpsText].forEach((txt) => {
      txt.textContent = gpsWord;
    });
    els.gpsStatusLabel.textContent = gpsWord;
  }

  function renderTimelineAndLegs() {
    if (!state.sim) return;
    const wins = state.sim.windows;
    const pct = 100 / Math.max(1, wins.length);

    const buildTrack = (container, field) => {
      container.innerHTML = "";
      wins.forEach((w) => {
        const val = w[field];
        if (!val) return;
        const div = document.createElement("div");
        div.className = `seg-slice ${val}` + (w.t_start_s > state.cursorS ? " dim" : "");
        div.style.width = `${pct}%`;
        div.title = `${w.t_start_s}s–${w.t_end_s}s: ${val} (${w.confidence}%)`;
        div.addEventListener("click", () => {
          state.cursorS = w.t_end_s;
          updateFrameVisuals();
        });
        container.appendChild(div);
      });
    };

    buildTrack(els.rawTrack, "raw_mode");
    buildTrack(els.smoothTrack, "smoothed_mode");
    const hasGt = wins.some((w) => w.ground_truth);
    els.gtTrackRow.style.display = hasGt ? "grid" : "none";
    if (hasGt) buildTrack(els.gtTrack, "ground_truth");

    els.tripEvalBadge.textContent = state.sim.trip_eval
      ? `Raw F1: ${state.sim.trip_eval.raw_macro_f1} | Smoothed F1: ${state.sim.trip_eval.smoothed_macro_f1} (Acc: ${(state.sim.trip_eval.smoothed_acc * 100).toFixed(1)}%)`
      : "Unlabeled User Recording (Live Inference)";

    const segs = state.sim.carbon.segments;
    els.legPills.innerHTML = "";
    segs.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "leg-pill";
      btn.innerHTML = `<i class="leg-dot" style="background:${MODE_COLORS[s.mode]}"></i>Leg ${idx + 1}: ${s.mode} (${s.start_s.toFixed(0)}s)`;
      btn.addEventListener("click", () => {
        state.cursorS = Math.min(state.sim.duration_s, s.start_s + 10);
        updateFrameVisuals();
      });
      els.legPills.appendChild(btn);
    });

    els.segmentsTableWrap.innerHTML = `
      <table>
        <thead><tr><th>Segment</th><th>Window</th><th>Distance</th><th>Source</th><th>g/pkm</th><th>CO₂</th></tr></thead>
        <tbody>${segs.map((s) => `
          <tr>
            <td><span class="m-chip ${s.mode}">${s.mode}</span></td>
            <td class="mono">${s.start_s.toFixed(0)}s – ${s.end_s.toFixed(0)}s</td>
            <td class="mono">${s.distance_km.toFixed(3)} km</td>
            <td>${s.distance_source}</td>
            <td class="mono">${s.emission_factor_g_per_pkm}</td>
            <td class="mono"><strong>${s.co2_g.toFixed(1)} g</strong></td>
          </tr>`).join("")}
        </tbody>
      </table>`;
  }

  function renderCarbon() {
    if (!state.sim) return;
    const c = state.sim.carbon;
    const cf = c.counterfactual;

    els.kpiDist.textContent = `${c.total_distance_km.toFixed(2)} km`;
    const hasUnderground = c.segments.some((s) => s.distance_source === "underground_metro_model");
    els.kpiDistNote.textContent = hasUnderground ? "GPS + Metro tunnel" : "GPS / Urban speed";

    els.kpiCo2.textContent = `${c.total_co2_g.toFixed(1)} g`;
    els.kpiVariantNote.textContent = c.car_auto_variant === "auto_rickshaw"
      ? "Auto-Rickshaw (68 g/pkm)"
      : `Passenger Car (${c.car_occupancy} occ)`;

    const perPkm = c.car_auto_variant === "auto_rickshaw"
      ? 68
      : Math.round(125 / Math.max(1, c.car_occupancy));
    els.variantFactorNote.textContent = `${perPkm} g CO₂/pkm`;

    els.kpiSave.textContent = `${cf.savings_g.toFixed(1)} g`;
    els.kpiSavePct.textContent = `${cf.reduction_pct.toFixed(1)}% (${cf.recommended_shift})`;
    els.kpiMonthly.textContent = `${cf.monthly_savings_kg.toFixed(2)} kg`;

    const maxCo2 = Math.max(1, c.total_co2_g, cf.if_metro.counterfactual_co2_g, cf.if_bus.counterfactual_co2_g);
    els.cfBarActual.style.width = `${(c.total_co2_g / maxCo2) * 100}%`;
    els.cfValActual.textContent = `${c.total_co2_g.toFixed(1)} g`;
    els.cfBarMetro.style.width = `${(cf.if_metro.counterfactual_co2_g / maxCo2) * 100}%`;
    els.cfValMetro.textContent = `${cf.if_metro.counterfactual_co2_g.toFixed(1)} g`;
    els.cfBarBus.style.width = `${(cf.if_bus.counterfactual_co2_g / maxCo2) * 100}%`;
    els.cfValBus.textContent = `${cf.if_bus.counterfactual_co2_g.toFixed(1)} g`;

    els.cfNarrative.textContent = c.car_auto_distance_km > 0
      ? `Shifting ${c.car_auto_distance_km.toFixed(2)} km of Car/Auto travel to Metro saves ${cf.if_metro.savings_g.toFixed(1)} g CO₂ (${cf.if_metro.reduction_pct.toFixed(1)}%), or ${cf.if_bus.savings_g.toFixed(1)} g CO₂ (${cf.if_bus.reduction_pct.toFixed(1)}%) by Bus.`
      : "This commute already avoids private motorized Car/Auto segments.";
  }

  function renderBenchmarksTab(overview) {
    if (!overview || !overview.eval_metrics) return;
    const em = overview.eval_metrics;
    const xgb = em.models.XGBoost_Baseline_34;
    const mlp = em.models.TinyML_Feature_MLP;
    const cnn = em.models.TinyML_DS_1D_CNN;

    els.modelCompareTable.innerHTML = `
      <table>
        <thead>
          <tr><th>Model</th><th>Flash</th><th>Arena SRAM</th><th>TFLM Ops</th><th>U3 Hips FP32 F1</th><th>U3 Hips INT8 F1</th><th>Drop</th></tr>
        </thead>
        <tbody>
          <tr><td>XGBoost Baseline (34 feat)</td><td>Host Only</td><td>—</td><td>Tree Ensemble</td><td class="mono">${xgb.macro_f1}</td><td>—</td><td>—</td></tr>
          <tr><td>DS-1D-CNN (250×2)</td><td class="mono">${cnn.int8_kb} KB</td><td class="mono">${cnn.est_arena_kb} KB</td><td class="mono">${cnn.ops.join(", ")}</td><td class="mono">${cnn.evals.u3_hips.fp32_macro_f1}</td><td class="mono">${cnn.evals.u3_hips.int8_macro_f1}</td><td class="mono">${cnn.evals.u3_hips.f1_drop_pct}%</td></tr>
          <tr><td><strong>Feature-MLP (Selected)</strong></td><td class="mono"><strong>${mlp.int8_kb} KB</strong></td><td class="mono"><strong>${mlp.est_arena_kb} KB</strong></td><td class="mono"><strong>${mlp.ops.join(", ")}</strong></td><td class="mono">${mlp.evals.u3_hips.fp32_macro_f1}</td><td class="mono"><strong>${mlp.evals.u3_hips.int8_macro_f1}</strong></td><td class="mono"><strong>${mlp.evals.u3_hips.f1_drop_pct}%</strong></td></tr>
        </tbody>
      </table>`;

    const cp = em.ablations.cross_placement_robustness;
    const sm = em.ablations.temporal_smoothing_u3_hips;
    els.crossPlacementChart.innerHTML = Object.entries(cp).map(([name, d]) => `
      <div class="cp-row">
        <div class="cp-title"><span>${name}</span><span class="mono muted-sm">${name.includes("Feature_MLP") ? `30s Smooth U3 Hips: ${sm.smoothed_30s_macro_f1} (+${sm.smoothing_gain_pct}%)` : ""}</span></div>
        <div class="cp-bars">
          <div class="cp-cell">Hips: <strong class="mono">${d.u3_hips.macro_f1}</strong></div>
          <div class="cp-cell">Hand: <strong class="mono">${d.u3_hand.macro_f1}</strong></div>
          <div class="cp-cell">Bag: <strong class="mono">${d.u3_bag.macro_f1}</strong></div>
        </div>
      </div>`).join("");

    const cm = mlp.evals.u3_hips.int8_confusion_matrix;
    els.confusionMatrixWrap.innerHTML = `
      <table class="cm-table">
        <thead><tr><th>True \\ Pred</th>${CLASSES.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>
          ${cm.map((row, rIdx) => {
            const rowSum = row.reduce((a, b) => a + b, 0) || 1;
            return `<tr><th>${CLASSES[rIdx]}</th>${row.map((val, cIdx) => {
              const alpha = Math.min(0.42, (val / rowSum) * 0.52);
              const bg = rIdx === cIdx ? `rgba(13,138,94,${alpha})` : `rgba(224,79,22,${alpha * 0.65})`;
              return `<td style="background:${bg}">${val}</td>`;
            }).join("")}</tr>`;
          }).join("")}
        </tbody>
      </table>`;
  }

  function updateFrameVisuals() {
    if (!state.sim) return;
    const maxS = state.sim.duration_s || 1;
    els.timeScrubber.max = String(Math.floor(maxS));
    els.timeScrubber.value = String(Math.floor(state.cursorS));
    els.timeDisplay.textContent = `${state.cursorS.toFixed(1)}s / ${maxS.toFixed(1)}s`;

    const win = getActiveWindow();
    renderOled(win);
    renderWaveform();
    renderProbsAndSmoother(win);
    renderRouteCanvas(win);
    renderHardware(win);

    const wins = state.sim.windows;
    if (wins.length) {
      [els.rawTrack, els.smoothTrack, els.gtTrack].forEach((track) => {
        Array.from(track.children).forEach((el, idx) => {
          if (wins[idx]) el.classList.toggle("dim", wins[idx].t_start_s > state.cursorS);
        });
      });
    }
  }

  function tick(ts) {
    if (state.lastFrameTs !== null && state.playing && state.sim) {
      const dt = Math.min(0.1, (ts - state.lastFrameTs) / 1000.0);
      state.cursorS += dt * state.speed;
      if (state.cursorS >= state.sim.duration_s) {
        state.cursorS = state.sim.duration_s;
        state.playing = false;
        els.playPauseBtn.textContent = "Replay";
        els.deviceStage.classList.add("paused");
      }
      updateFrameVisuals();
    }
    state.lastFrameTs = ts;
    requestAnimationFrame(tick);
  }

  async function runSimulation(preserveCursor = false) {
    const prevCursor = state.cursorS;
    const payload = { car_auto_variant: state.variant, car_occupancy: state.occupancy };
    const endpoint = state.customCsv ? "/api/upload_phyphox" : "/api/simulate";
    if (state.customCsv) {
      payload.csv_text = state.customCsv;
      payload.filename = state.customFilename || "uploaded_phyphox.csv";
    } else {
      payload.trip = state.tripName;
    }

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Simulation request failed");

    state.sim = data;
    state.cursorS = preserveCursor ? Math.min(prevCursor, data.duration_s) : Math.min(12.0, data.duration_s);
    els.schemaBadge.textContent = `Schema: ${data.schema_type} (${data.original_hz} Hz)`;
    els.runtimeBadge.textContent = `${data.runtime_backend} (INT8)`;

    renderTimelineAndLegs();
    renderCarbon();
    updateInspector();
    updateFrameVisuals();
  }

  async function init() {
    const res = await fetch("/api/overview");
    state.overview = await res.json();
    renderBenchmarksTab(state.overview);

    els.tripSelect.innerHTML = state.overview.trips
      .map((t) => `<option value="${t.filename}">${t.label} (${t.size_kb} KB)</option>`)
      .join("");
    els.tripSelect.value = state.tripName;

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        const isLive = btn.dataset.tab === "live";
        els.tabLive.classList.toggle("hidden", !isLive);
        els.tabBenchmarks.classList.toggle("hidden", isLive);
      });
    });

    // 2D Hardware board & shell controls
    els.boardNanoBtn.addEventListener("click", () => {
      state.board = "nano33";
      applyHardwareView();
      renderOled(getActiveWindow());
    });
    els.boardEspBtn.addEventListener("click", () => {
      state.board = "esp32";
      applyHardwareView();
      renderOled(getActiveWindow());
    });
    els.shellPcbBtn.addEventListener("click", () => {
      state.shellView = "pcb";
      applyHardwareView();
    });
    els.shellCaseBtn.addEventListener("click", () => {
      state.shellView = "case";
      applyHardwareView();
    });

    document.querySelectorAll(".hw-part").forEach((partEl) => {
      const selectPart = () => {
        state.selectedPart = partEl.dataset.part;
        updateInspector();
      };
      partEl.addEventListener("click", selectPart);
      partEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectPart();
        }
      });
    });
    els.oledCanvas.addEventListener("click", () => {
      state.selectedPart = "oled";
      updateInspector();
    });

    // Playback & Trip Controls
    els.tripSelect.addEventListener("change", async () => {
      state.customCsv = null;
      state.tripName = els.tripSelect.value;
      state.playing = true;
      els.playPauseBtn.textContent = "Pause";
      els.deviceStage.classList.remove("paused");
      await runSimulation(false);
    });

    els.playPauseBtn.addEventListener("click", () => {
      if (state.sim && state.cursorS >= state.sim.duration_s) state.cursorS = 0;
      state.playing = !state.playing;
      els.playPauseBtn.textContent = state.playing ? "Pause" : "Play";
      els.deviceStage.classList.toggle("paused", !state.playing);
    });

    els.resetBtn.addEventListener("click", () => {
      state.cursorS = 0;
      state.playing = true;
      els.playPauseBtn.textContent = "Pause";
      els.deviceStage.classList.remove("paused");
      updateFrameVisuals();
    });

    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.speed = Number(btn.dataset.speed);
      });
    });

    els.timeScrubber.addEventListener("input", () => {
      state.cursorS = Number(els.timeScrubber.value);
      updateFrameVisuals();
    });
    els.toggleGyroTrace.addEventListener("change", () => renderWaveform());

    const setVariant = async (variant) => {
      state.variant = variant;
      els.btnAuto.classList.toggle("active", variant === "auto_rickshaw");
      els.btnCar.classList.toggle("active", variant === "passenger_car");
      els.occRow.classList.toggle("disabled", variant === "auto_rickshaw");
      await runSimulation(true);
    };
    els.btnAuto.addEventListener("click", () => setVariant("auto_rickshaw"));
    els.btnCar.addEventListener("click", () => setVariant("passenger_car"));
    els.occSlider.addEventListener("input", () => {
      state.occupancy = Number(els.occSlider.value);
      els.occVal.textContent = String(state.occupancy);
    });
    els.occSlider.addEventListener("change", () => runSimulation(true));

    const handleFile = async (file) => {
      if (!file) return;
      els.uploadStatus.textContent = `Uploading ${file.name}...`;
      state.customCsv = await file.text();
      state.customFilename = file.name;
      state.playing = true;
      els.playPauseBtn.textContent = "Pause";
      els.deviceStage.classList.remove("paused");
      await runSimulation(false);
      els.uploadStatus.textContent = `Active upload: ${file.name} (${state.sim.schema_type})`;
    };

    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
    els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
      handleFile(e.dataTransfer.files[0]);
    });

    els.occRow.classList.add("disabled");
    applyHardwareView();
    await runSimulation(false);
    requestAnimationFrame(tick);
  }

  init().catch((err) => {
    console.error("CommuteCarbon UI initialization failed:", err);
  });
})();
