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

function initAccessibilityAndTouchEnhancements() {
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
