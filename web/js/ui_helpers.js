/**
 * MÓDULO DE ACCESIBILIDAD, IMPRESIONES REALES BANDIT (CTR) Y SOPORTE TÁCTIL MÓVIL (v8.0)
 * Separa responsabilidades transversales de UI fuera de app.js:
 * 1. Cierre accesible con tecla `Escape` para todos los modales abiertos.
 * 2. Tracking real de impresiones visuales expuestas en viewport para el Contextual Bandit UCB1
 *    (contabilizando `pulls` incluso cuando el usuario NO hace clic -> CTR real = rewards / impressions).
 * 3. Soporte para pantallas táctiles / móviles (donde no existe mouseenter >= 800ms),
 *    detectando lectura activa en centro de pantalla en dispositivos sin hover.
 */

const BANDIT_IMPRESSION_STATE = {
  seenInBatch: new Set(),
  pendingCount: 0,
  flushTimer: null,
  observer: null
};

// Configuración Centralizada Storytelling with Data para Gráficos Interactivos Oscuros (100% accesible, cero rojo+verde)
window.SWD_DARK_THEME = {
  bg: "#121212",
  cardBg: "#161616",
  title: "#F1F5F9",
  subtitle: "#94A3B8",
  axis: "#94A3B8",
  grid: "#1F2937",
  spine: "#334155",
  contextLight: "#475569",
  contextMid: "#64748B",
  accent: "#38BDF8",       // Foco primario: Azul Cobalto Claro (accesible para daltonismo)
  accentDeep: "#0284C7",
  contrast: "#F59E0B",     // Foco secundario / contraste: Ámbar Cálido
  monoScale: [
    [0.0, "#141A23"],
    [0.25, "#172E47"],
    [0.55, "#1D4E89"],
    [0.80, "#0284C7"],
    [1.0, "#38BDF8"]
  ]
};

function initAccessibilityAndTouchEnhancements() {
  // Redimensionar automáticamente gráficos Plotly al desplegar cualquier acordeón minimalista (<details>)
  document.querySelectorAll("details.minimal-drawer").forEach(det => {
    det.addEventListener("toggle", () => {
      if (det.open && typeof Plotly !== "undefined") {
        setTimeout(() => {
          det.querySelectorAll(".js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
        }, 40);
      }
    });
  });

  // 1. Cerrar cualquier ventana modal activa al presionar la tecla Escape
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      const mainModal = document.getElementById("modal-backdrop");
      const graphModal = document.getElementById("graph-fullscreen-backdrop");
      const profileDrop = document.getElementById("profile-dropdown");

      if (graphModal && graphModal.classList.contains("active")) {
        graphModal.classList.remove("active");
        return;
      }
      if (mainModal && mainModal.classList.contains("active") && typeof closeModal === "function") {
        closeModal();
        return;
      }
      if (profileDrop && profileDrop.style.display !== "none") {
        profileDrop.style.display = "none";
      }
    }
  });

  // 2. Observador de Impresiones Reales en Viewport (Bandit CTR + Dwell Táctil Móvil)
  const isTouchDevice = window.matchMedia && window.matchMedia("(hover: none)").matches;

  if ("IntersectionObserver" in window) {
    BANDIT_IMPRESSION_STATE.observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (!entry.isIntersecting) return;
        const card = entry.target;
        const tconst = card.dataset.tconst;
        if (!tconst || BANDIT_IMPRESSION_STATE.seenInBatch.has(tconst)) return;

        BANDIT_IMPRESSION_STATE.seenInBatch.add(tconst);
        BANDIT_IMPRESSION_STATE.pendingCount += 1;
        scheduleBanditImpressionFlush();

        // En pantallas táctiles (celulares/tablets), si una tarjeta permanece visible >= 1400ms,
        // registrar señal implícita ligera equivalente al hover de escritorio
        if (isTouchDevice && typeof sendInteraction === "function") {
          setTimeout(() => {
            const rect = card.getBoundingClientRect();
            const stillVisible = rect.top >= 0 && rect.bottom <= window.innerHeight;
            if (stillVisible && card.dataset.touchTracked !== "1") {
              card.dataset.touchTracked = "1";
              sendInteraction({
                event_type: "hover",
                tconst: tconst,
                title: card.dataset.title || "",
                genres: card.dataset.genres || "",
                country_code: card.dataset.country || "",
                dwell_ms: 1000
              });
            }
          }, 1400);
        }
      });
    }, { threshold: 0.65 });
  }
}

function observeCardForBanditImpressions(cardEl, movie) {
  if (!cardEl || !movie) return;
  cardEl.dataset.title = movie.primaryTitle || "";
  cardEl.dataset.genres = movie.genres || "";
  cardEl.dataset.country = movie.domestic_region || "";
  if (BANDIT_IMPRESSION_STATE.observer) {
    BANDIT_IMPRESSION_STATE.observer.observe(cardEl);
  }
}

function scheduleBanditImpressionFlush() {
  if (BANDIT_IMPRESSION_STATE.flushTimer) return;
  BANDIT_IMPRESSION_STATE.flushTimer = setTimeout(async () => {
    const countToSend = BANDIT_IMPRESSION_STATE.pendingCount;
    BANDIT_IMPRESSION_STATE.pendingCount = 0;
    BANDIT_IMPRESSION_STATE.flushTimer = null;
    if (countToSend <= 0 || typeof CONFIG === "undefined") return;

    try {
      await fetch(`${CONFIG.API_BASE}/api/user/impressions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: CONFIG.SESSION_ID,
          impressions: countToSend,
          arm: (typeof STATE !== "undefined" && STATE.userProfile) ? STATE.userProfile.active_bandit_arm : "global_hit"
        })
      });
    } catch (_) {
      // Silencioso en segundo plano
    }
  }, 2200);
}

// ==============================================================================
// 4. LABORATORIO INTERACTIVO DE MACHINE LEARNING (PR-AUC, ANONIMIZACIÓN & SIMULADOR)
// ==============================================================================

let _ML_LAB_DATA_CACHE = null;
let _ML_LAB_INIT_DONE = false;

async function loadAndRenderMLInvestmentLab() {
  const sectionEl = document.getElementById("ml-models-lab-section");
  if (!sectionEl) return;

  try {
    if (!_ML_LAB_DATA_CACHE) {
      const res = await fetch(`${CONFIG.API_BASE}/api/investment-model/metrics`);
      if (!res.ok) return;
      _ML_LAB_DATA_CACHE = await res.json();
    }
    const ml = _ML_LAB_DATA_CACHE;
    if (!ml || !ml.stage4_selected_champions) return;

    const m1 = ml.stage4_selected_champions.model_1_success;
    const m2 = ml.stage4_selected_champions.model_2_internationalization;
    const anon = ml.country_anonymization_ablation || {};
    const contrast = ml.country_investment_engine_test_contrast || {};
    const split = ml.stratified_split || {};

    const m1Short = (m1.selected_algorithm || "").replace(/^\d+\.\s*/, "");
    const m2Short = (m2.selected_algorithm || "").replace(/^\d+\.\s*/, "");

    const k1Val = document.getElementById("ml-kpi-m1-val");
    const k1Sub = document.getElementById("ml-kpi-m1-sub");
    if (k1Val) k1Val.textContent = `PR-AUC ${m1.test_final_metrics.pr_auc.toFixed(4)}`;
    if (k1Sub) k1Sub.textContent = `${m1Short} • ROC-AUC ${m1.test_final_metrics.roc_auc.toFixed(4)} • F1 ${m1.test_final_metrics.f1_score.toFixed(3)}`;

    const k2Val = document.getElementById("ml-kpi-m2-val");
    const k2Sub = document.getElementById("ml-kpi-m2-sub");
    if (k2Val) k2Val.textContent = `PR-AUC ${m2.test_final_metrics.pr_auc.toFixed(4)}`;
    if (k2Sub) k2Sub.textContent = `${m2Short} • ROC-AUC ${m2.test_final_metrics.roc_auc.toFixed(4)} • F1 ${m2.test_final_metrics.f1_score.toFixed(3)}`;

    if (anon.anonymized_country_blind_model && anon.explicit_country_id_model) {
      const aBlind = anon.anonymized_country_blind_model;
      const aId = anon.explicit_country_id_model;
      const gapReduction = ((1 - (aBlind.overfitting_gap_pr_auc / Math.max(0.0001, aId.overfitting_gap_pr_auc))) * 100).toFixed(0);
      const kAnonVal = document.getElementById("ml-kpi-anon-val");
      const kAnonSub = document.getElementById("ml-kpi-anon-sub");
      if (kAnonVal) kAnonVal.textContent = `-${gapReduction}% Gap Overfit`;
      if (kAnonSub) {
        kAnonSub.textContent = `Países nuevos (GroupKFold): PR-AUC ${aBlind.unseen_countries_groupkfold_pr_auc} vs ${aId.unseen_countries_groupkfold_pr_auc}`;
      }
    }

    const kSpVal = document.getElementById("ml-kpi-spearman-val");
    const kSpSub = document.getElementById("ml-kpi-spearman-sub");
    if (kSpVal) kSpVal.textContent = `Spearman ρ = ${contrast.spearman_predicted_vs_real_in_test}`;
    if (kSpSub) kSpSub.textContent = `Empirical Bayes + 90% LCB (${(split.test_15_pct_rows || 8009).toLocaleString()} obras Test)`;

    renderMLValidationCurvesPlotly(ml);
    renderMLTestRealityAndCalibration(ml);
    renderMLTablesAndOutliers(ml);
    renderMLRecommenderAndSimulator(ml);

    if (!_ML_LAB_INIT_DONE) {
      _ML_LAB_INIT_DONE = true;
      sectionEl.querySelectorAll(".ml-tab-btn").forEach(btn => {
        btn.onclick = () => {
          sectionEl.querySelectorAll(".ml-tab-btn").forEach(b => b.classList.remove("active"));
          sectionEl.querySelectorAll(".ml-tab-pane").forEach(p => p.classList.remove("active"));
          btn.classList.add("active");
          const pane = document.getElementById(`ml-pane-${btn.dataset.mltab}`);
          if (pane) {
            pane.classList.add("active");
            if (typeof Plotly !== "undefined") {
              pane.querySelectorAll(".js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
            }
          }
        };
      });
      initLiveMLProjectSimulator();
    }
  } catch (err) {
    console.warn("[ML Lab] Error inicializando panel de modelos:", err);
  }
}

function renderMLValidationCurvesPlotly(ml) {
  if (typeof Plotly === "undefined" || !ml.interactive_curves) return;
  const T = window.SWD_DARK_THEME;
  const champ1 = ml.stage4_selected_champions?.model_1_success?.selected_algorithm || "";
  const champ2 = ml.stage4_selected_champions?.model_2_internationalization?.selected_algorithm || "";

  // Jerarquía SWD: 'todo a gris primero', baseline lineal en ámbar punteado, sólo el campeón en azul intenso
  const getStyle = (mName, champKey) => {
    if (mName === champKey) return { color: T.accent, dash: "solid", width: 3.0 };
    if (mName.includes("Logistic")) return { color: T.contrast, dash: "dash", width: 1.9 };
    return { color: T.contextLight, dash: "solid", width: 1.3 };
  };

  const baseLayout = (xTitle, yTitle) => ({
    paper_bgcolor: T.bg,
    plot_bgcolor: T.bg,
    margin: { l: 48, r: 16, t: 10, b: 40 },
    legend: { font: { color: T.subtitle, size: 9.3 }, bgcolor: "rgba(18,18,18,0.0)", x: 0.02, y: 0.04 },
    xaxis: { title: { text: xTitle, font: { color: T.axis, size: 10.5 } }, tickfont: { color: T.axis }, showgrid: false, linecolor: T.spine, range: [0, 100], ticksuffix: "%" },
    yaxis: { title: { text: yTitle, font: { color: T.axis, size: 10.5 } }, tickfont: { color: T.axis }, gridcolor: T.grid, linecolor: T.spine, range: [0, 102], ticksuffix: "%" }
  });

  [
    ["model_1_success", "ml-plotly-pr-m1", "ml-plotly-roc-m1", ml.stratified_split?.y_success_prevalence_pct?.validation || 16.11, champ1],
    ["model_2_internationalization", "ml-plotly-pr-m2", "ml-plotly-roc-m2", ml.stratified_split?.y_intl_prevalence_pct?.validation || 36.56, champ2]
  ].forEach(([taskKey, prId, rocId, prevBasePct, champKey]) => {
    const prBox = document.getElementById(prId);
    const rocBox = document.getElementById(rocId);
    const prDict = ml.interactive_curves.validation_pr?.[taskKey] || {};
    const rocDict = ml.interactive_curves.validation_roc?.[taskKey] || {};
    const metricsDict = ml.stage3_validation_comparison?.[taskKey] || {};

    const orderedEntries = (dictObj) => Object.entries(dictObj).sort(([a], [b]) => {
      const rank = (k) => (k === champKey ? 2 : (k.includes("Logistic") ? 1 : 0));
      return rank(a) - rank(b);
    });

    if (prBox) {
      const prTraces = orderedEntries(prDict).map(([mName, xy]) => {
        const st = getStyle(mName, champKey);
        const prVal = metricsDict[mName]?.pr_auc?.toFixed(3) || "";
        const isFocus = mName === champKey || mName.includes("Logistic");
        return {
          x: xy.x.map(v => v * 100),
          y: xy.y.map(v => v * 100),
          mode: "lines",
          showlegend: isFocus,
          name: `${mName === champKey ? "Campeón: " : "Baseline: "}${mName.replace(/^\d+\.\s*/, "").split(" (")[0]} (${prVal})`,
          line: { color: st.color, dash: st.dash, width: st.width }
        };
      });
      prTraces.push({
        x: [0, 100], y: [prevBasePct, prevBasePct], mode: "lines",
        name: `Azar base (${prevBasePct.toFixed(1)}%)`,
        line: { color: T.contextMid, dash: "dot", width: 1.2 }
      });
      const layPR = baseLayout("Recall (% positivos detectados)", "Precisión (% aciertos)");
      layPR.legend = { font: { color: "#cbd5e1", size: 9.4 }, bgcolor: "rgba(18,18,18,0.0)", x: 0.36, y: 0.98 };
      Plotly.newPlot(prBox, prTraces, layPR, { responsive: true, displayModeBar: false });
    }

    if (rocBox) {
      const rocTraces = orderedEntries(rocDict).map(([mName, xy]) => {
        const st = getStyle(mName, champKey);
        const aucVal = metricsDict[mName]?.roc_auc?.toFixed(3) || "";
        const isFocus = mName === champKey || mName.includes("Logistic");
        return {
          x: xy.x.map(v => v * 100),
          y: xy.y.map(v => v * 100),
          mode: "lines",
          showlegend: isFocus,
          name: `${mName === champKey ? "Campeón: " : "Baseline: "}${mName.replace(/^\d+\.\s*/, "").split(" (")[0]} (${aucVal})`,
          line: { color: st.color, dash: st.dash, width: st.width }
        };
      });
      rocTraces.push({
        x: [0, 100], y: [0, 100], mode: "lines", name: "Azar (0.500)",
        line: { color: T.contextMid, dash: "dot", width: 1.2 }
      });
      const layROC = baseLayout("Tasa de Falsos Positivos", "Sensibilidad (Recall)");
      layROC.legend = { font: { color: "#cbd5e1", size: 9.4 }, bgcolor: "rgba(18,18,18,0.0)", x: 0.38, y: 0.05 };
      Plotly.newPlot(rocBox, rocTraces, layROC, { responsive: true, displayModeBar: false });
    }
  });
}

function renderMLTestRealityAndCalibration(ml) {
  if (typeof Plotly === "undefined") return;
  const T = window.SWD_DARK_THEME;
  const countries = (ml.country_investment_engine_test_contrast?.top_15_recommended_countries || []).slice(0, 10).reverse();
  const cBox = document.getElementById("ml-plotly-country-contrast");
  if (cBox && countries.length) {
    // Contraste accesible Azul Cobalto (Realidad Test) vs Ámbar (Predicción Ex-Ante), cero rojo+verde
    Plotly.newPlot(cBox, [
      {
        type: "bar", orientation: "h",
        y: countries.map(c => c.pais),
        x: countries.map(c => c.pred_top30_slate_conjunto_pct),
        name: "Predicho Ex-Ante (Empirical Bayes)",
        marker: { color: T.contrast }
      },
      {
        type: "bar", orientation: "h",
        y: countries.map(c => c.pais),
        x: countries.map(c => c.real_test_top30_seleccionado_exito_intl_pct),
        name: "Realidad Observada en Test (15%)",
        marker: { color: T.accent }
      }
    ], {
      barmode: "group",
      bargap: 0.24,
      paper_bgcolor: T.bg,
      plot_bgcolor: T.bg,
      margin: { l: 132, r: 18, t: 24, b: 38 },
      legend: { orientation: "h", x: 0, y: 1.13, font: { color: "#cbd5e1", size: 10 } },
      xaxis: { title: { text: "Tasa Conjunta Éxito + Exportación (%)", font: { color: T.axis, size: 10.5 } }, tickfont: { color: T.axis }, gridcolor: T.grid, ticksuffix: "%" },
      yaxis: { tickfont: { color: "#e2e8f0", size: 10.5 }, showgrid: false }
    }, { responsive: true, displayModeBar: false });
  }

  const calBox = document.getElementById("ml-plotly-calibration");
  const cal1 = ml.interactive_curves?.test_calibration?.model_1_success;
  const cal2 = ml.interactive_curves?.test_calibration?.model_2_internationalization;
  if (calBox && cal1 && cal2) {
    Plotly.newPlot(calBox, [
      { x: [0, 100], y: [0, 100], mode: "lines", name: "Calibración Ideal 1:1", line: { color: T.contextMid, dash: "dash", width: 1.3 } },
      { x: cal1.pred.map(v => v * 100), y: cal1.real.map(v => v * 100), mode: "lines", name: "Modelo 1 Éxito (Test)", line: { color: T.accent, width: 2.8 } },
      { x: cal2.pred.map(v => v * 100), y: cal2.real.map(v => v * 100), mode: "lines", name: "Modelo 2 Exportación (Test)", line: { color: T.contrast, width: 2.8 } }
    ], {
      paper_bgcolor: T.bg,
      plot_bgcolor: T.bg,
      margin: { l: 48, r: 16, t: 24, b: 38 },
      legend: { orientation: "h", x: 0, y: 1.13, font: { color: "#cbd5e1", size: 10 } },
      xaxis: { title: { text: "Probabilidad Predicha Ex-Ante", font: { color: T.axis, size: 10.5 } }, tickfont: { color: T.axis }, showgrid: false, linecolor: T.spine, range: [0, 100], ticksuffix: "%" },
      yaxis: { title: { text: "Frecuencia Real en Test (15%)", font: { color: T.axis, size: 10.5 } }, tickfont: { color: T.axis }, gridcolor: T.grid, range: [0, 102], ticksuffix: "%" }
    }, { responsive: true, displayModeBar: false });
  }

  const cmContainer = document.getElementById("ml-confusion-and-features-box");
  if (cmContainer) {
    const m1 = ml.stage4_selected_champions.model_1_success;
    const m2 = ml.stage4_selected_champions.model_2_internationalization;
    const cm1 = m1.test_confusion_matrix || [[0, 0], [0, 0]];
    const cm2 = m2.test_confusion_matrix || [[0, 0], [0, 0]];
    const topF1 = (m1.top_features || []).slice(0, 5).map(f => `<span style="background:#1e1e1e; border:1px solid #333; padding:2px 7px; border-radius:4px; font-size:10.5px;">${f.feature}: <strong>|SHAP| ${Number(f.importance_share).toFixed(2)}</strong></span>`).join(" ");
    const topF2 = (m2.top_features || []).slice(0, 5).map(f => `<span style="background:#1e1e1e; border:1px solid #333; padding:2px 7px; border-radius:4px; font-size:10.5px;">${f.feature}: <strong>|SHAP| ${Number(f.importance_share).toFixed(2)}</strong></span>`).join(" ");

    cmContainer.innerHTML = `
      <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px;">
        <h4 style="font-size:13px; margin-bottom:8px;">Matriz de Confusión en Test — Modelo 1 (Éxito • Brier ${m1.test_final_metrics.brier_score})</h4>
        <table class="ml-mini-table">
          <tr><th>Test Reservado (15%)</th><th>Pred: No Éxito (0)</th><th>Pred: Éxito (1)</th></tr>
          <tr><td><strong>Real: No Éxito (0)</strong></td><td style="color:#46d369; font-weight:700;">TN = ${cm1[0][0].toLocaleString()}</td><td style="color:#ff8080;">FP = ${cm1[0][1].toLocaleString()}</td></tr>
          <tr><td><strong>Real: Éxito (1)</strong></td><td style="color:#ffc107;">FN = ${cm1[1][0].toLocaleString()}</td><td style="color:#46d369; font-weight:700;">TP = ${cm1[1][1].toLocaleString()}</td></tr>
        </table>
        <div style="margin-top:8px; font-size:11px; color:#999;">Variables clave M1: ${topF1 || "Historial director & elenco"}</div>
      </div>
      <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px;">
        <h4 style="font-size:13px; margin-bottom:8px;">Matriz de Confusión en Test — Modelo 2 (Internacional • Brier ${m2.test_final_metrics.brier_score})</h4>
        <table class="ml-mini-table">
          <tr><th>Test Reservado (15%)</th><th>Pred: Local (0)</th><th>Pred: Internacional (1)</th></tr>
          <tr><td><strong>Real: Local (0)</strong></td><td style="color:#46d369; font-weight:700;">TN = ${cm2[0][0].toLocaleString()}</td><td style="color:#ff8080;">FP = ${cm2[0][1].toLocaleString()}</td></tr>
          <tr><td><strong>Real: Internacional (1)</strong></td><td style="color:#ffc107;">FN = ${cm2[1][0].toLocaleString()}</td><td style="color:#46d369; font-weight:700;">TP = ${cm2[1][1].toLocaleString()}</td></tr>
        </table>
        <div style="margin-top:8px; font-size:11px; color:#999;">Variables clave M2: ${topF2 || "Formato, elenco & tramo ecosistema"}</div>
      </div>
    `;
  }
}

function renderMLTablesAndOutliers(ml) {
  const box = document.getElementById("ml-validation-tables-container");
  if (!box) return;

  const buildRows = (taskKey, taskObj, champName) => Object.entries(taskObj || {}).map(([mName, d]) => {
    const isWin = mName === champName;
    const kf = ml.stratified_5fold_cv_on_train?.[taskKey]?.[mName];
    const kfStr = kf ? `${kf.pr_auc_mean.toFixed(4)} ± ${kf.pr_auc_std.toFixed(3)}` : "—";
    return `
      <tr style="${isWin ? 'background:rgba(229,9,20,0.16); font-weight:700;' : ''}">
        <td>${isWin ? "🏆 " : ""}${mName.replace(/^\d+\.\s*/, "")}</td>
        <td style="color:#9ad1ff;">${kfStr}</td>
        <td style="color:#46d369; font-weight:700;">${d.pr_auc.toFixed(4)}</td>
        <td>${d.roc_auc.toFixed(4)}</td>
        <td>${d.f1_score.toFixed(4)}</td>
        <td>${d.log_loss.toFixed(4)}</td>
      </tr>
    `;
  }).join("");

  const anon = ml.country_anonymization_ablation || {};
  const aId = anon.explicit_country_id_model || {};
  const aAn = anon.anonymized_country_blind_model || {};
  const chainAb = ml.classifier_chain_joint_ablation || {};
  const wfRows = (ml.walk_forward_temporal_validation || []).map(w => `
    <tr>
      <td><strong>${w.train_window} &rarr; ${w.test_year}</strong></td>
      <td>${w.test_rows.toLocaleString()}</td>
      <td style="color:#e50914; font-weight:700;">${w.m1_success_pr_auc.toFixed(4)} <span style="color:#777;">(base ${w.m1_success_base_rate.toFixed(2)})</span></td>
      <td style="color:#46d369; font-weight:700;">${w.m2_intl_pr_auc.toFixed(4)} <span style="color:#777;">(base ${w.m2_intl_base_rate.toFixed(2)})</span></td>
      <td>${w.m1_roc_auc.toFixed(4)} / ${w.m2_roc_auc.toFixed(4)}</td>
    </tr>
  `).join("");

  const outRows = (ml.stage2_outliers_train_diagnostics || []).slice(0, 5).map(o => `
    <tr>
      <td><code>${o.variable}</code></td>
      <td>${o.train_nulls.toLocaleString()}</td>
      <td>${o.min_train} / ${o.median_train} / ${o.max_train}</td>
      <td>${o.iqr_outliers_pct}%</td>
      <td style="color:#bbb;">${o.applied_strategy}</td>
    </tr>
  `).join("");

  box.innerHTML = `
    <div class="maps-analytics-grid" style="margin-bottom:14px;">
      <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px; overflow-x:auto;">
        <h4 style="font-size:13px; margin-bottom:6px;">5-Fold Stratified CV + Validation (15%) — Modelo 1: Éxito</h4>
        <table class="ml-mini-table">
          <tr><th>Algoritmo</th><th>5-Fold PR-AUC (μ±σ)</th><th>Val PR-AUC</th><th>ROC-AUC</th><th>F1</th><th>LogLoss</th></tr>
          ${buildRows("model_1_success", ml.stage3_validation_comparison?.model_1_success, ml.stage4_selected_champions?.model_1_success?.selected_algorithm)}
        </table>
      </div>
      <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px; overflow-x:auto;">
        <h4 style="font-size:13px; margin-bottom:6px;">5-Fold Stratified CV + Validation (15%) — Modelo 2: Internacionalización</h4>
        <table class="ml-mini-table">
          <tr><th>Algoritmo</th><th>5-Fold PR-AUC (μ±σ)</th><th>Val PR-AUC</th><th>ROC-AUC</th><th>F1</th><th>LogLoss</th></tr>
          ${buildRows("model_2_internationalization", ml.stage3_validation_comparison?.model_2_internationalization, ml.stage4_selected_champions?.model_2_internationalization?.selected_algorithm)}
        </table>
      </div>
    </div>
    <div class="maps-analytics-grid" style="margin-bottom:14px;">
      <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px; overflow-x:auto;">
        <h4 style="font-size:13px; color:#9ad1ff; margin-bottom:6px;">⏳ Validación Temporal Walk-Forward (Ventana Expansiva 2015..t &rarr; t+1)</h4>
        <table class="ml-mini-table">
          <tr><th>Ventana Temporal</th><th>Obras Test</th><th>M1 Éxito PR-AUC</th><th>M2 Intl PR-AUC</th><th>ROC-AUC (M1 / M2)</th></tr>
          ${wfRows}
        </table>
      </div>
      <div style="background:#121212; border:1px solid #262626; border-left:3px solid #ffc107; border-radius:6px; padding:12px;">
        <h4 style="font-size:13px; color:#ffd54f; margin-bottom:6px;">🛡️ Anonimización de País (GroupKFold) + Classifier Chain</h4>
        <table class="ml-mini-table" style="margin-bottom:8px;">
          <tr><th>Representación en X</th><th>Gap Overfit</th><th>Países Nuevos (GroupKFold PR-AUC)</th><th>Log-Loss ↓</th></tr>
          <tr>
            <td>Con ID País Explícito</td>
            <td style="color:#ff8080;">${aId.overfitting_gap_pr_auc ?? "—"}</td>
            <td>${aId.unseen_countries_groupkfold_pr_auc ?? "—"}</td>
            <td>${aId.unseen_countries_groupkfold_logloss ?? "—"}</td>
          </tr>
          <tr style="background:rgba(70,211,105,0.13); font-weight:700;">
            <td>✅ País Anonimizado (Activo)</td>
            <td style="color:#46d369;">${aAn.overfitting_gap_pr_auc ?? "—"}</td>
            <td style="color:#46d369;">${aAn.unseen_countries_groupkfold_pr_auc ?? "—"}</td>
            <td style="color:#46d369;">${aAn.unseen_countries_groupkfold_logloss ?? "—"}</td>
          </tr>
        </table>
        <div style="font-size:11px; color:#bbb; line-height:1.5;">
          🔗 <strong>Stacking Classifier Chain + Isotonic OOF:</strong> PR-AUC Conjunto <strong>${chainAb.classifier_chain_val_joint_pr_auc ?? "—"}</strong> (Brier <strong>${chainAb.classifier_chain_val_brier ?? "—"}</strong> vs. indep. ${chainAb.independent_product_val_brier ?? "—"}).<br>
          ⚖️ <strong>Supervivencia IPSW:</strong> Universo base ${(ml.ipsw_survivorship_correction?.unfiltered_basics_2015_2023_universe || 0).toLocaleString()} obras • Cero fuga de caché TMDB • Sin <code>startYear</code> crudo.
        </div>
      </div>
    </div>
    <div style="background:#121212; border:1px solid #262626; border-radius:6px; padding:12px; overflow-x:auto;">
      <h4 style="font-size:13px; margin-bottom:6px;">Diagnóstico de Outliers Calculado Exclusivamente en Train (70%)</h4>
      <table class="ml-mini-table">
        <tr><th>Variable</th><th>Nulos en Train</th><th>Mín / Mediana / Máx</th><th>Outliers IQR%</th><th>Estrategia en Pipeline</th></tr>
        ${outRows}
      </table>
    </div>
  `;
}

function renderMLRecommenderAndSimulator(ml) {
  const rec = ml.user_recommender_pr_auc_movielens || {};
  const models = rec.models || {};
  const cardsBox = document.getElementById("ml-recommender-summary-cards");
  if (cardsBox && models.Hibrido_NLP_Grafo_v5) {
    const h = models.Hibrido_NLP_Grafo_v5;
    const g = models.Baseline_Solo_Generos || { recall_at_10_pct: 0.5, map_pr_auc: 0.0036 };
    const multVsGen = (h.recall_at_10_pct / Math.max(0.1, g.recall_at_10_pct)).toFixed(1);
    cardsBox.innerHTML = `
      <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:8px; text-align:center;">
        <div style="background:#191919; padding:8px; border-radius:5px; border:1px solid #2b2b2b;">
          <div style="font-size:10px; color:#888;">Recall@10 (LambdaMART)</div>
          <strong style="color:#46d369; font-size:16px;">${h.recall_at_10_pct}%</strong>
          <div style="font-size:10px; color:#aaa;">${multVsGen}x vs Géneros (${g.recall_at_10_pct}%)</div>
        </div>
        <div style="background:#191919; padding:8px; border-radius:5px; border:1px solid #2b2b2b;">
          <div style="font-size:10px; color:#888;">MAP / PR-AUC Ranking</div>
          <strong style="color:#e50914; font-size:16px;">${h.map_pr_auc}</strong>
          <div style="font-size:10px; color:#aaa;">400 usuarios reales</div>
        </div>
        <div style="background:#191919; padding:8px; border-radius:5px; border:1px solid #2b2b2b;">
          <div style="font-size:10px; color:#888;">Cobertura CF Catálogo</div>
          <strong style="color:#ffc107; font-size:16px;">${rec.cf_catalog_projected_coverage_pct || 100}%</strong>
          <div style="font-size:10px; color:#aaa;">Películas + Series TV</div>
        </div>
      </div>
    `;
  }

  const prRecEl = document.getElementById("ml-plotly-rec-pr");
  if (prRecEl && typeof Plotly !== "undefined" && models.Hibrido_NLP_Grafo_v5) {
    const T = window.SWD_DARK_THEME;
    // Barras horizontales ordenadas: foco exclusivo en LambdaMART (#38BDF8), baselines en gris neutro (#475569)
    const namesMap = [
      ["Baseline_Solo_Generos", "Solo Géneros", T.contextLight],
      ["Baseline_Popularidad", "Popularidad Global", T.contextLight],
      ["Solo_Contenido_y_Grafo", "Contenido + Grafo 2-Hop", T.contextLight],
      ["Hibrido_NLP_Grafo_v5", "Híbrido v13 (LambdaMART)", T.accent]
    ];
    Plotly.newPlot(prRecEl, [{
      type: "bar",
      orientation: "h",
      y: namesMap.map(x => x[1]),
      x: namesMap.map(x => models[x[0]]?.recall_at_10_pct || 0),
      marker: { color: namesMap.map(x => x[2]) },
      text: namesMap.map(x => `${models[x[0]]?.recall_at_10_pct || 0}%`),
      textposition: "outside",
      cliponaxis: false
    }], {
      bargap: 0.28,
      paper_bgcolor: T.bg,
      plot_bgcolor: T.bg,
      margin: { l: 150, r: 46, t: 10, b: 28 },
      xaxis: { showticklabels: false, showgrid: false, zeroline: false, range: [0, 7.2] },
      yaxis: { tickfont: { color: "#e2e8f0", size: 10.5 }, showgrid: false }
    }, { responsive: true, displayModeBar: false });
  }
}

function initLiveMLProjectSimulator() {
  const budgetSlider = document.getElementById("ml-sim-budget");
  const budgetLbl = document.getElementById("ml-sim-budget-lbl");
  const runBtn = document.getElementById("btn-run-ml-sim");
  const outBox = document.getElementById("ml-sim-output-box");
  if (!runBtn || !outBox) return;

  if (budgetSlider && budgetLbl) {
    budgetSlider.oninput = () => {
      budgetLbl.textContent = `USD ${Number(budgetSlider.value).toFixed(1)}M`;
    };
  }

  const runPrediction = async () => {
    try {
      const payload = {
        titleType: document.getElementById("ml-sim-type")?.value || "tvSeries",
        primary_genre: document.getElementById("ml-sim-g1")?.value || "Thriller",
        secondary_genre: document.getElementById("ml-sim-g2")?.value || "Drama",
        runtimeMinutes: Number(document.getElementById("ml-sim-runtime")?.value || 55),
        director_tier: document.getElementById("ml-sim-dir")?.value || "proven",
        writer_tier: document.getElementById("ml-sim-writer")?.value || "proven",
        cast_tier: document.getElementById("ml-sim-cast")?.value || "proven",
        budget_usd_m: Number(budgetSlider?.value || 6.0),
        pitch_text: document.getElementById("ml-sim-pitch")?.value || "",
        multimarket_cast: Boolean(document.getElementById("ml-sim-bridge")?.checked),
        is_franchise_ip: Boolean(document.getElementById("ml-sim-ip")?.checked)
      };
      const res = await fetch(`${CONFIG.API_BASE}/api/investment-model/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const pred = await res.json();
      if (!pred || pred.error) return;

      const hubsHtml = (pred.recommended_hubs_for_project || []).slice(0, 4).map(h => `
        <span style="background:#1c1c1c; border:1px solid #333; padding:3px 8px; border-radius:4px; font-size:11px;">
          <strong>${h.pais}</strong>: ~${h.exitos_internacionales_esperados_por_20m} hits esp. / USD 20M
        </span>
      `).join(" ");

      // Barras TreeSHAP accesibles para daltonismo: Azul Cobalto (+) vs Ámbar (-) con signos +/- explícitos
      const shapHtml = (pred.treeshap_local_drivers || []).slice(0, 5).map(s => {
        const pos = s.shap_logodds >= 0;
        const barCol = pos ? "#38BDF8" : "#F59E0B";
        const pctW = Math.min(100, Math.round(Math.abs(s.shap_logodds) * 90));
        return `
          <div style="display:grid; grid-template-columns:170px 1fr 60px; align-items:center; gap:8px; font-size:10.5px; margin-bottom:4px;">
            <span style="color:#cbd5e1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${s.factor}</span>
            <div style="background:#252525; height:6px; border-radius:3px; overflow:hidden;">
              <div style="width:${pctW}%; height:100%; background:${barCol};"></div>
            </div>
            <strong style="text-align:right; color:${barCol};">${pos ? '+' : ''}${s.shap_logodds}</strong>
          </div>
        `;
      }).join("");

      outBox.innerHTML = `
        <div style="background:#181818; border:1px solid #303030; border-radius:6px; padding:10px 12px;">
          <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:8px; text-align:center; margin-bottom:8px;">
            <div><div style="font-size:10px; color:#999;">P(Éxito • Chain M1)</div><strong style="font-size:17px; color:#e50914;">${pred.prob_success_pct}%</strong></div>
            <div><div style="font-size:10px; color:#999;">P(Internacional • M2)</div><strong style="font-size:17px; color:#4cc9f0;">${pred.prob_international_pct}%</strong></div>
            <div><div style="font-size:10px; color:#999;">Éxito Conjunto Exacto</div><strong style="font-size:17px; color:#46d369;">${pred.prob_joint_global_hit_pct}%</strong></div>
          </div>
          <div style="font-size:11.5px; color:#ffd54f; font-weight:700; margin-bottom:6px;">Dictamen ML: ${pred.verdict}</div>
          ${shapHtml ? `<div style="border-top:1px solid #292929; padding-top:6px; margin-bottom:7px;"><div style="font-size:10px; color:#999; text-transform:uppercase; margin-bottom:4px;">🔍 Explicabilidad Local TreeSHAP (Log-Odds):</div>${shapHtml}</div>` : ""}
          <div style="font-size:11px; color:#aaa; display:flex; flex-wrap:wrap; gap:6px;">Mejor retorno por USD 20M: ${hubsHtml}</div>
        </div>
      `;
    } catch (err) {
      console.warn("[ML Simulator] Error:", err);
    }
  };

  runBtn.onclick = runPrediction;
  runPrediction();
}

function openMLModelsDrawer() {
  const drawer = document.getElementById("drawer-ml-models");
  if (drawer) {
    drawer.open = true;
    setTimeout(() => {
      if (typeof Plotly !== "undefined") {
        drawer.querySelectorAll(".js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
      }
      drawer.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 60);
  }
}
