(() => {
  "use strict";

  const MAX_RECOMMENDED_BYTES = 10 * 1024 * 1024;
  const VALID_DETAIL_KEYS = new Set(["forgery", "ai", "metadata", "person"]);

  const STATUS_LABELS = {
    ok: "Tamamlandı (ok)",
    uncertain: "Belirsiz (uncertain)",
    unavailable: "Mevcut değil (unavailable)",
    error: "Hata (error)",
  };

  const MODE_LABELS = {
    real: "Hazır (Gerçek)",
    mock: "Mock (Bağlı değil)",
    error: "Başlatma hatası",
  };

  const TAG_STATE_LABELS = {
    found: "AI etiketi bulundu",
    not_found: "Etiket bulunamadı (kanıt değil)",
    unreadable: "Metadata okunamadı",
  };

  const el = {
    healthBadge: document.getElementById("healthBadge"),
    versionFooter: document.getElementById("versionFooter"),
    systemOverallChip: document.getElementById("systemOverallChip"),
    modulesSummaryBadge: document.getElementById("modulesSummaryBadge"),
    moduleStatusBar: document.getElementById("moduleStatusBar"),
    refreshStatusBtn: document.getElementById("refreshStatusBtn"),
    uploadSection: document.getElementById("uploadSection"),
    reportSection: document.getElementById("reportSection"),
    detailSection: document.getElementById("detailSection"),
    systemSection: document.getElementById("systemSection"),
    reportThumb: document.getElementById("reportThumb"),
    reportThumbFallback: document.getElementById("reportThumbFallback"),
    newAnalysisBtn: document.getElementById("newAnalysisBtn"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    selectFileBtn: document.getElementById("selectFileBtn"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    clearBtn: document.getElementById("clearBtn"),
    selectedFileText: document.getElementById("selectedFileText"),
    previewImage: document.getElementById("previewImage"),
    previewPlaceholder: document.getElementById("previewPlaceholder"),
    previewMeta: document.getElementById("previewMeta"),
    gifNotice: document.getElementById("gifNotice"),
    sizeWarningNotice: document.getElementById("sizeWarningNotice"),
    loadingBanner: document.getElementById("loadingBanner"),
    loadingTimer: document.getElementById("loadingTimer"),
    cancelBtn: document.getElementById("cancelBtn"),
    infoBanner: document.getElementById("infoBanner"),
    errorBanner: document.getElementById("errorBanner"),
    errorTitle: document.getElementById("errorTitle"),
    errorDetail: document.getElementById("errorDetail"),
    errorHint: document.getElementById("errorHint"),
    retryBtn: document.getElementById("retryBtn"),
    warningsSection: document.getElementById("warningsSection"),
    warningsCountBadge: document.getElementById("warningsCountBadge"),
    analysisMetaBadge: document.getElementById("analysisMetaBadge"),
    warningsList: document.getElementById("warningsList"),
    overallStatusDot: document.getElementById("overallStatusDot"),
    overallStatusLabel: document.getElementById("overallStatusLabel"),
    overallHeadline: document.getElementById("overallHeadline"),
    overallSubtext: document.getElementById("overallSubtext"),
    listClassicalSummary: document.getElementById("listClassicalSummary"),
    listClassicalPill: document.getElementById("listClassicalPill"),
    listAiSummary: document.getElementById("listAiSummary"),
    listAiPill: document.getElementById("listAiPill"),
    listMetadataSummary: document.getElementById("listMetadataSummary"),
    listMetadataPill: document.getElementById("listMetadataPill"),
    listPersonSummary: document.getElementById("listPersonSummary"),
    listPersonPill: document.getElementById("listPersonPill"),
    classicalStatus: document.getElementById("classicalStatus"),
    classicalSummary: document.getElementById("classicalSummary"),
    classicalMeta: document.getElementById("classicalMeta"),
    classicalCanvasWrapper: document.getElementById("classicalCanvasWrapper"),
    classicalCanvas: document.getElementById("classicalCanvas"),
    classicalMessage: document.getElementById("classicalMessage"),
    classicalFindings: document.getElementById("classicalFindings"),
    aiOverallBadge: document.getElementById("aiOverallBadge"),
    aiSummary: document.getElementById("aiSummary"),
    aiModelsContainer: document.getElementById("aiModelsContainer"),
    metadataStatus: document.getElementById("metadataStatus"),
    metadataTagState: document.getElementById("metadataTagState"),
    metadataHeadline: document.getElementById("metadataHeadline"),
    metadataSummary: document.getElementById("metadataSummary"),
    metadataMessage: document.getElementById("metadataMessage"),
    metadataFindingsBody: document.getElementById("metadataFindingsBody"),
    personCountBadge: document.getElementById("personCountBadge"),
    personHeadline: document.getElementById("personHeadline"),
    personCanvas: document.getElementById("personCanvas"),
    personInteractHint: document.getElementById("personInteractHint"),
    personsTableBody: document.getElementById("personsTableBody"),
    rawJsonOutput: document.getElementById("rawJsonOutput"),
    copyJsonBtn: document.getElementById("copyJsonBtn"),
    downloadJsonBtn: document.getElementById("downloadJsonBtn"),
  };

  let selectedFile = null;
  let previewObjectUrl = null;
  let lastRawJson = "";
  let lastAnalysisData = null;
  let highlightedPersonId = null;
  let activeAbortController = null;
  let elapsedIntervalId = null;
  let resizeTimeoutId = null;
  let activeDetailKey = null;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function applyStatusPill(node, status, customText) {
    if (!node) return;
    node.className = "status-pill";
    const key = status || "neutral";
    if (key === "ok") node.classList.add("status-ok");
    else if (key === "uncertain") node.classList.add("status-uncertain");
    else if (key === "unavailable") node.classList.add("status-unavailable");
    else if (key === "error") node.classList.add("status-error");
    node.textContent = customText || STATUS_LABELS[status] || status || "—";
  }

  function showInfo(message) {
    el.infoBanner.textContent = message;
    el.infoBanner.classList.remove("d-none");
  }

  function hideInfo() {
    el.infoBanner.classList.add("d-none");
    el.infoBanner.textContent = "";
  }

  function showError(title, detail, hint, allowRetry) {
    el.errorTitle.textContent = title;
    el.errorDetail.textContent = detail || "";
    el.errorHint.textContent = hint || "";
    el.retryBtn.classList.toggle("d-none", !allowRetry);
    el.errorBanner.classList.remove("d-none");
  }

  function hideError() {
    el.errorBanner.classList.add("d-none");
    el.errorTitle.textContent = "";
    el.errorDetail.textContent = "";
    el.errorHint.textContent = "";
    el.retryBtn.classList.add("d-none");
  }

  function stopElapsedTimer() {
    if (elapsedIntervalId !== null) {
      clearInterval(elapsedIntervalId);
      elapsedIntervalId = null;
    }
  }

  function setLoading(isLoading) {
    el.uploadSection.setAttribute("aria-busy", String(isLoading));
    el.loadingBanner.classList.toggle("d-none", !isLoading);
    el.analyzeBtn.disabled = isLoading || !selectedFile;
    el.selectFileBtn.disabled = isLoading;
    el.clearBtn.disabled = isLoading || !selectedFile;

    if (isLoading) {
      const startedAt = Date.now();
      el.loadingTimer.textContent = "0.0 sn";
      stopElapsedTimer();
      elapsedIntervalId = setInterval(() => {
        const seconds = (Date.now() - startedAt) / 1000;
        el.loadingTimer.textContent = `${seconds.toFixed(1)} sn`;
      }, 100);
    } else {
      stopElapsedTimer();
    }
  }

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  /* Hash-based 4-screen router (zero backend changes; preserves Back/Forward & refresh safety) */
  function parseRoute(hash) {
    const clean = String(hash || "#/").replace(/^#/, "");
    if (clean === "" || clean === "/") {
      return { screen: "home", detailKey: null };
    }
    if (clean === "/rapor") {
      return { screen: "report", detailKey: null };
    }
    if (clean === "/sistem") {
      return { screen: "system", detailKey: null };
    }
    if (clean.startsWith("/detay/")) {
      let key = clean.slice("/detay/".length);
      while (key.endsWith("/")) {
        key = key.slice(0, -1);
      }
      if (VALID_DETAIL_KEYS.has(key)) {
        return { screen: "detail", detailKey: key };
      }
    }
    return { screen: "home", detailKey: null };
  }

  function updateSideNav(screen) {
    const homeLink = document.querySelector('.side-nav-item[data-nav="home"]');
    const reportLink = document.querySelector('.side-nav-item[data-nav="report"]');
    const systemLink = document.querySelector('.side-nav-item[data-nav="system"]');
    const hasReport = Boolean(lastAnalysisData);

    if (homeLink) {
      homeLink.classList.toggle("is-active", screen === "home");
    }
    if (reportLink) {
      reportLink.classList.toggle("is-disabled", !hasReport);
      reportLink.setAttribute("aria-disabled", String(!hasReport));
      reportLink.classList.toggle("is-active", screen === "report" || screen === "detail");
    }
    if (systemLink) {
      systemLink.classList.toggle("is-active", screen === "system");
    }
  }

  function updateDetailTabs(detailKey) {
    const tabs = document.querySelectorAll(".detail-tab[data-detail-tab]");
    tabs.forEach((tab) => {
      tab.classList.toggle("is-active", tab.getAttribute("data-detail-tab") === detailKey);
    });
  }

  function navigateTo(hash, replace) {
    if (replace) {
      window.history.replaceState(null, "", hash);
      applyRoute();
      return;
    }
    if (window.location.hash === hash) {
      applyRoute();
    } else {
      window.location.hash = hash;
    }
  }

  function applyRoute() {
    let { screen, detailKey } = parseRoute(window.location.hash);

    if ((screen === "report" || screen === "detail") && !lastAnalysisData) {
      screen = "home";
      detailKey = null;
      if (window.location.hash && window.location.hash !== "#/") {
        window.history.replaceState(null, "", "#/");
      }
    }

    el.uploadSection.classList.toggle("d-none", screen !== "home");
    el.reportSection.classList.toggle("d-none", screen !== "report");
    el.detailSection.classList.toggle("d-none", screen !== "detail");
    el.systemSection.classList.toggle("d-none", screen !== "system");
    activeDetailKey = screen === "detail" ? detailKey : null;

    if (screen === "detail") {
      updateDetailTabs(detailKey);
      const panels = el.detailSection.querySelectorAll(".detail-panel[data-detail]");
      panels.forEach((panel) => {
        panel.classList.toggle("d-none", panel.getAttribute("data-detail") !== detailKey);
      });
      if (lastAnalysisData) {
        requestAnimationFrame(() => {
          if (detailKey === "forgery") {
            drawClassicalRegions(lastAnalysisData.image_info, lastAnalysisData.classical.findings);
          } else if (detailKey === "person") {
            drawPersonBoxes(lastAnalysisData.image_info, lastAnalysisData.persons);
          }
        });
      }
    }

    updateSideNav(screen);
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function resetPreview() {
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    selectedFile = null;
    lastRawJson = "";
    lastAnalysisData = null;
    highlightedPersonId = null;
    el.fileInput.value = "";
    el.previewImage.src = "";
    el.previewImage.classList.add("d-none");
    el.previewPlaceholder.classList.remove("d-none");
    el.previewPlaceholder.textContent = "Seçtiğiniz fotoğraf burada önizlenir.";
    el.previewMeta.textContent = "";
    el.reportThumb.src = "";
    el.reportThumb.classList.add("d-none");
    el.reportThumbFallback.classList.remove("d-none");
    el.selectedFileText.textContent = "Henüz dosya seçilmedi.";
    el.gifNotice.classList.add("d-none");
    el.sizeWarningNotice.classList.add("d-none");
    el.warningsSection.classList.add("d-none");
    el.classicalCanvasWrapper.classList.add("d-none");
    el.personInteractHint.classList.add("d-none");
    el.rawJsonOutput.textContent = "";
    hideError();
    hideInfo();
    el.analyzeBtn.disabled = true;
    el.clearBtn.disabled = true;
    updateSideNav("home");
    navigateTo("#/", false);
  }

  function handleSelectedFile(file) {
    if (!file) return;
    hideError();
    hideInfo();
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
    }

    selectedFile = file;
    highlightedPersonId = null;
    el.selectedFileText.textContent = `Seçilen dosya: ${file.name} · ${formatBytes(file.size)}`;
    el.analyzeBtn.disabled = false;
    el.clearBtn.disabled = false;

    const looksLikeGif =
      file.type === "image/gif" || file.name.toLowerCase().endsWith(".gif");
    el.gifNotice.classList.toggle("d-none", !looksLikeGif);
    el.sizeWarningNotice.classList.toggle("d-none", file.size <= MAX_RECOMMENDED_BYTES);

    previewObjectUrl = URL.createObjectURL(file);
    el.previewImage.onload = () => {
      el.previewImage.classList.remove("d-none");
      el.previewPlaceholder.classList.add("d-none");
      el.previewMeta.textContent = `${el.previewImage.naturalWidth} × ${el.previewImage.naturalHeight} px · ${formatBytes(file.size)}`;
      el.reportThumb.src = previewObjectUrl;
      el.reportThumb.classList.remove("d-none");
      el.reportThumbFallback.classList.add("d-none");
    };
    el.previewImage.onerror = () => {
      el.previewImage.classList.add("d-none");
      el.previewPlaceholder.classList.remove("d-none");
      el.previewPlaceholder.textContent =
        "Tarayıcı bu dosyayı görüntü olarak önizleyemedi (bozuk veya uzantısı değiştirilmiş sahte bir dosya olabilir). 'Analizi Başlat' ile içerik doğrulaması ve ayrıntılı neden raporu alınabilir.";
      el.previewMeta.textContent = `${file.name} · ${formatBytes(file.size)}`;
      el.reportThumb.classList.add("d-none");
      el.reportThumbFallback.classList.remove("d-none");
    };
    el.previewImage.src = previewObjectUrl;
  }

  function renderModuleBar(payload) {
    clearChildren(el.moduleStatusBar);
    const realCount = payload.modules.filter((m) => m.mode === "real").length;
    const totalCount = payload.modules.length;
    applyStatusPill(
      el.modulesSummaryBadge,
      payload.overall_status === "degraded" ? "error" : payload.has_mock_modules ? "uncertain" : "ok",
      `${realCount}/${totalCount} modül aktif`
    );
    el.systemOverallChip.textContent = `Genel durum: ${payload.overall_status} · ${
      payload.has_mock_modules ? "mock modül var" : "tümü gerçek"
    }`;

    payload.modules.forEach((mod) => {
      const chip = document.createElement("div");
      chip.className = "module-chip";

      const head = document.createElement("div");
      head.className = "module-chip-head";
      const ownerSpan = document.createElement("span");
      ownerSpan.className = "module-chip-owner";
      ownerSpan.textContent = `${mod.user_stories.join(" / ")} · ${mod.owner}`;
      const badge = document.createElement("span");
      applyStatusPill(badge, mod.status, MODE_LABELS[mod.mode] || mod.status);
      head.append(ownerSpan, badge);

      const title = document.createElement("div");
      title.className = "module-chip-name";
      title.textContent = mod.display_name;

      const detail = document.createElement("div");
      detail.className = "module-chip-detail";
      detail.textContent = mod.detail || "Durum açıklaması yok.";

      chip.append(head, title, detail);
      el.moduleStatusBar.appendChild(chip);
    });
  }

  function renderWarnings(data) {
    clearChildren(el.warningsList);
    const info = data.image_info;
    el.analysisMetaBadge.textContent = `ID: ${data.analysis_id.slice(0, 8)} · ${info.format} · ${info.width}×${info.height} px`;

    if (info.frame_policy_note) {
      el.gifNotice.classList.remove("d-none");
    }

    const items = Array.isArray(data.warnings) ? data.warnings : [];
    items.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      el.warningsList.appendChild(li);
    });
    el.warningsCountBadge.textContent = `${items.length} not / uyarı`;
    el.warningsSection.classList.toggle("d-none", items.length === 0);
  }

  function friendlyAiLabel(model) {
    if (model.status === "error" || model.status === "unavailable") {
      return "Bu model şu an çalıştırılamadı; diğer modül sonuçları korundu.";
    }
    if (model.status === "uncertain") {
      if (model.score !== null && model.score !== undefined) {
        return `Belirsiz bantta sonuç (sinyal: %${Math.round(model.score * 100)}).`;
      }
      return "Kesin bir sonuç üretilemedi.";
    }
    if (model.score === null || model.score === undefined) return "Sonuç alınamadı.";

    const pct = Math.round(model.score * 100);
    const threshold = model.threshold !== null && model.threshold !== undefined ? model.threshold : 0.5;
    if (model.score >= threshold) {
      return `Sentetik / yapay zekâ sinyali yüksek (%${pct}).`;
    }
    return `Sentetik / yapay zekâ sinyali düşük (%${pct}).`;
  }

  function renderOverallSummary(data) {
    const classical = data.classical || {};
    const models = Array.isArray(data.ai_models) ? data.ai_models : [];
    const metadata = data.metadata || {};
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    const findingsCount = Array.isArray(classical.findings) ? classical.findings.length : 0;

    const activeModels = models.filter((m) => m.status === "ok" && m.score !== null && m.score !== undefined);
    const failedModels = models.filter((m) => m.status === "error" || m.status === "unavailable");
    const highAi = activeModels.some(
      (m) => m.score >= (m.threshold !== null && m.threshold !== undefined ? m.threshold : 0.5)
    );
    const hasMismatchWarning = warnings.some((w) => w.toLowerCase().includes("uzantı-içerik uyuşmazlığı"));

    const hasFailure =
      classical.status === "error" ||
      classical.status === "unavailable" ||
      metadata.tag_state === "unreadable" ||
      failedModels.length > 0 ||
      data.person_count === null ||
      data.person_count === undefined;
    const hasCopyPaste = findingsCount > 0;
    const isMirroredCopyPaste =
      hasCopyPaste && String(classical.message || "").toLowerCase().includes("aynalanmış");
    const hasAlert = hasCopyPaste || highAi || metadata.tag_state === "found" || hasMismatchWarning;

    el.overallStatusDot.className = "status-dot";
    if (hasAlert) {
      el.overallStatusDot.classList.add("dot-uncertain");
      if (hasCopyPaste) {
        el.overallStatusLabel.textContent = isMirroredCopyPaste
          ? "Aynalanmış Copy-Paste Bulgusu"
          : "Copy-Paste (Kopyala-Yapıştır) Bulgusu";
        el.overallHeadline.textContent = isMirroredCopyPaste
          ? "Aynalanmış copy-paste (kopyala-yapıştır) belirtisi tespit edildi"
          : "Copy-paste (kopyala-yapıştır) belirtisi tespit edildi";
        const extraAiNote = highAi ? " AI modelleri de ek sentetik sinyal üretti." : "";
        el.overallSubtext.textContent =
          `SIFT görsel karşılaştırma ${findingsCount} şüpheli kopya bölge saptadı.${extraAiNote} İşaretli bölgeleri görmek için 'Görsel karşılaştırma' satırına tıklayın.`;
      } else {
        el.overallStatusLabel.textContent = "Dikkat edilmesi gereken bulgu";
        el.overallHeadline.textContent = hasMismatchWarning
          ? "Uzantı-içerik uyuşmazlığı veya incelemeye değer bulgu tespit edildi"
          : "İncelenmeye değer bazı işaretler bulundu";
        el.overallSubtext.textContent = hasFailure
          ? "Bazı kontroller tamamlanamadı; mevcut sonuçları ve uyarıları aşağıda görebilirsiniz."
          : "Uyarıları inceleyip ilgili kategori satırına tıklayarak ayrıntılara geçebilirsiniz.";
      }
    } else if (hasFailure) {
      el.overallStatusDot.classList.add("dot-error");
      el.overallStatusLabel.textContent = "Kısmi sonuç";
      el.overallHeadline.textContent = "Bazı analiz modülleri tamamlanamadı";
      el.overallSubtext.textContent =
        "Tamamlanan bölümler korunarak listelenmiştir; başarısız kontroller başarılı sayılmaz.";
    } else if (classical.status === "uncertain") {
      el.overallStatusDot.classList.add("dot-uncertain");
      el.overallStatusLabel.textContent = "Belirsiz sonuç";
      el.overallHeadline.textContent = "Görsel hakkında kesin bir sonuç üretilemedi";
      el.overallSubtext.textContent =
        "Doku, ışık veya çözünürlük nedeniyle bazı kontroller belirsiz kaldı.";
    } else {
      el.overallStatusDot.classList.add("dot-ok");
      el.overallStatusLabel.textContent = "Analiz tamamlandı";
      el.overallHeadline.textContent = "Belirgin bir sahtecilik işareti öne çıkmadı";
      el.overallSubtext.textContent = "Her kategorinin teknik ayrıntısı için ilgili satırı seçin.";
    }
  }

  function computeCanvasScale(wrapper, imageWidth) {
    const availableW = Math.max(240, Math.min(640, (wrapper.clientWidth || 560) - 24));
    return Math.min(1, availableW / imageWidth);
  }

  function prepareImageCanvas(canvas, wrapper, imageInfo) {
    const ctx = canvas.getContext("2d");
    const img = el.previewImage;
    if (!ctx || !img || !img.complete || img.naturalWidth === 0) {
      return null;
    }
    const scale = computeCanvasScale(wrapper, imageInfo.width);
    canvas.width = Math.max(1, Math.round(imageInfo.width * scale));
    canvas.height = Math.max(1, Math.round(imageInfo.height * scale));
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return { ctx, scale };
  }

  function drawLabeledBox(ctx, bbox, scale, opts) {
    const [x1, y1, x2, y2] = bbox;
    const rx = x1 * scale;
    const ry = y1 * scale;
    const rw = (x2 - x1) * scale;
    const rh = (y2 - y1) * scale;

    ctx.save();
    ctx.lineWidth = opts.lineWidth || 2;
    ctx.strokeStyle = opts.color;
    if (opts.fillColor) {
      ctx.fillStyle = opts.fillColor;
      ctx.fillRect(rx, ry, rw, rh);
    }
    ctx.strokeRect(rx, ry, rw, rh);

    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, sans-serif";
    const labelW = ctx.measureText(opts.label).width + 12;
    ctx.fillStyle = opts.color;
    ctx.fillRect(rx, Math.max(0, ry - 20), labelW, 20);
    ctx.fillStyle = "#100d15";
    ctx.fillText(opts.label, rx + 6, Math.max(14, ry - 6));
    ctx.restore();
  }

  function drawClassicalRegions(imageInfo, findings) {
    const boxed = (findings || []).filter((f) => Array.isArray(f.bbox) && f.bbox.length === 4);
    if (boxed.length === 0) {
      el.classicalCanvasWrapper.classList.add("d-none");
      return;
    }

    el.classicalCanvasWrapper.classList.remove("d-none");
    const prepared = prepareImageCanvas(el.classicalCanvas, el.classicalCanvasWrapper, imageInfo);
    if (!prepared) {
      el.classicalCanvasWrapper.classList.add("d-none");
      return;
    }

    boxed.forEach((finding, idx) => {
      drawLabeledBox(prepared.ctx, finding.bbox, prepared.scale, {
        label: `Bölge #${idx + 1}`,
        color: "#d0ad75",
      });
    });
  }

  function renderClassical(classical, imageInfo) {
    const findings = Array.isArray(classical.findings) ? classical.findings : [];
    const algoPrefix = classical.algorithm ? `${classical.algorithm}: ` : "";
    let pillStatus = "ok";
    let pillText = "Bulgu yok";
    let summaryText = `${algoPrefix}Şüpheli kopyala-yapıştır eşleşmesi tespit edilmedi.`;

    if (classical.status === "error" || classical.status === "unavailable") {
      pillStatus = classical.status;
      pillText = classical.status === "error" ? "Hata" : "Mevcut değil";
      summaryText = `${algoPrefix}Görsel karşılaştırma şu an tamamlanamadı.`;
    } else if (classical.status === "uncertain") {
      pillStatus = "uncertain";
      pillText = "Belirsiz";
      summaryText = `${algoPrefix}Yetersiz özellik noktası veya doku nedeniyle kesin sonuca varılamadı.`;
    } else if (findings.length > 0) {
      const isMirrored = String(classical.message || "").toLowerCase().includes("aynalanmış");
      pillStatus = "uncertain";
      pillText = isMirrored
        ? `Aynalı Copy-Paste (${findings.length} bölge)`
        : `Copy-Paste (${findings.length} bölge)`;
      summaryText = isMirrored
        ? `${algoPrefix}Aynalanmış copy-paste (kopyala-yapıştır) tespit edildi (${findings.length} şüpheli bölge).`
        : `${algoPrefix}Copy-paste (kopyala-yapıştır) tespit edildi (${findings.length} şüpheli bölge).`;
    }

    applyStatusPill(el.classicalStatus, pillStatus, pillText);
    el.classicalSummary.textContent = summaryText;
    applyStatusPill(el.listClassicalPill, pillStatus, pillText);
    el.listClassicalSummary.textContent = summaryText;

    if (activeDetailKey === "forgery") {
      drawClassicalRegions(imageInfo, findings);
    }

    const metaParts = [];
    if (classical.algorithm) metaParts.push(`Algoritma: ${classical.algorithm}`);
    if (classical.keypoint_count !== null && classical.keypoint_count !== undefined) {
      metaParts.push(`Özellik noktası: ${classical.keypoint_count}`);
    }
    if (classical.match_count !== null && classical.match_count !== undefined) {
      metaParts.push(`Eşleşme: ${classical.match_count}`);
    }
    el.classicalMeta.textContent = metaParts.join(" · ");

    const msgParts = [];
    if (classical.message) msgParts.push(classical.message);
    if (classical.error_detail) msgParts.push(`Teknik detay: ${classical.error_detail}`);
    el.classicalMessage.textContent = msgParts.join(" ") || "Ek açıklama yok.";

    clearChildren(el.classicalFindings);
    if (findings.length === 0) {
      const li = document.createElement("li");
      li.textContent = "Raporlanan klasik bulgu yok.";
      el.classicalFindings.appendChild(li);
      return;
    }
    findings.forEach((f, idx) => {
      const li = document.createElement("li");
      const extras = [];
      if (f.match_count !== null && f.match_count !== undefined) extras.push(`eşleşme: ${f.match_count}`);
      if (f.confidence !== null && f.confidence !== undefined) extras.push(`güven: ${f.confidence.toFixed(2)}`);
      if (Array.isArray(f.bbox) && f.bbox.length === 4) {
        const coords = f.bbox.map((v) => Math.round(v)).join(", ");
        extras.push(`kutu: [${coords}]`);
      }
      const suffix = extras.length > 0 ? ` (${extras.join(" · ")})` : "";
      li.textContent = `Bölge #${idx + 1}: ${f.description}${suffix}`;
      el.classicalFindings.appendChild(li);
    });
  }

  function renderAIModels(models) {
    clearChildren(el.aiModelsContainer);

    let pillStatus = "unavailable";
    let pillText = "Mevcut değil";
    let summaryText = "Yapay zekâ değerlendirmesi şu an yapılamadı.";

    if (models && models.length > 0) {
      const okModels = models.filter((m) => m.status === "ok" && m.score !== null && m.score !== undefined);
      const uncertainModels = models.filter((m) => m.status === "uncertain");
      const hasHigh = okModels.some(
        (m) => m.score >= (m.threshold !== null && m.threshold !== undefined ? m.threshold : 0.5)
      );

      if (okModels.length === 0 && uncertainModels.length === 0) {
        pillStatus = "error";
        pillText = "Tamamlanamadı";
        summaryText = "Yapay zekâ modelleri çalıştırılamadı.";
      } else if (hasHigh) {
        pillStatus = "uncertain";
        pillText = "Yüksek sinyal";
        summaryText = "En az bir bağımsız modelde sentetik/AI sinyali eşik üzerinde çıktı.";
      } else if (okModels.length === 0 && uncertainModels.length > 0) {
        pillStatus = "uncertain";
        pillText = "Belirsiz";
        summaryText = "Bağımsız AI modelleri belirsiz aralıkta kaldı.";
      } else {
        pillStatus = "ok";
        pillText = "Düşük sinyal";
        summaryText = `${models.length} bağımsız model incelendi; belirgin yapay zekâ izi öne çıkmadı.`;
      }
    }

    applyStatusPill(el.aiOverallBadge, pillStatus, pillText);
    el.aiSummary.textContent = summaryText;
    applyStatusPill(el.listAiPill, pillStatus, pillText);
    el.listAiSummary.textContent = summaryText;

    if (!models || models.length === 0) {
      const p = document.createElement("p");
      p.className = "tech-text";
      p.textContent = "Tanımlı AI modeli yok.";
      el.aiModelsContainer.appendChild(p);
      return;
    }

    models.forEach((model) => {
      const card = document.createElement("div");
      card.className = "ai-model-card";

      const top = document.createElement("div");
      top.className = "ai-model-top";
      const name = document.createElement("span");
      name.className = "ai-model-name";
      name.textContent = model.model_version ? `${model.name} (${model.model_version})` : model.name;
      const badge = document.createElement("span");
      applyStatusPill(badge, model.status);
      top.append(name, badge);
      card.appendChild(top);

      const metrics = document.createElement("div");
      metrics.className = "ai-model-metrics";
      const scoreText = model.score !== null && model.score !== undefined ? model.score.toFixed(3) : "—";
      const threshText =
        model.threshold !== null && model.threshold !== undefined
          ? ` | Eşik: ${model.threshold.toFixed(2)}`
          : "";
      const labelText = model.label || "—";
      metrics.textContent = `Skor: ${scoreText}${threshText} | Etiket: ${labelText}`;
      card.appendChild(metrics);

      const verdict = document.createElement("p");
      verdict.className = "ai-model-verdict";
      verdict.textContent = friendlyAiLabel(model);
      card.appendChild(verdict);

      if (model.score !== null && model.score !== undefined) {
        const track = document.createElement("div");
        track.className = "score-track";
        const fill = document.createElement("div");
        fill.className = "score-fill";
        fill.style.width = `${Math.max(0, Math.min(100, model.score * 100))}%`;
        track.appendChild(fill);
        if (model.threshold !== null && model.threshold !== undefined) {
          const marker = document.createElement("div");
          marker.className = "score-threshold";
          marker.style.left = `${Math.max(0, Math.min(100, model.threshold * 100))}%`;
          marker.title = `Eşik: ${model.threshold.toFixed(2)}`;
          track.appendChild(marker);
        }
        const scale = document.createElement("div");
        scale.className = "score-scale";
        scale.innerHTML = "<span>0.0 (Düşük)</span><span>1.0 (Yüksek)</span>";
        card.append(track, scale);
      }

      if (model.score_meaning) {
        const meaning = document.createElement("p");
        meaning.className = "ai-model-meaning";
        meaning.textContent = model.score_meaning;
        card.appendChild(meaning);
      }

      if (model.error_detail) {
        const err = document.createElement("p");
        err.className = "ai-model-error";
        err.textContent = `Teknik not: ${model.error_detail}`;
        card.appendChild(err);
      }

      el.aiModelsContainer.appendChild(card);
    });
  }

  function renderMetadata(metadata) {
    applyStatusPill(el.metadataStatus, metadata.status);
    const tagText = metadata.tag_state ? TAG_STATE_LABELS[metadata.tag_state] : "Etiket durumu yok";
    const tagStyle =
      metadata.tag_state === "found"
        ? "uncertain"
        : metadata.tag_state === "unreadable"
          ? "error"
          : "unavailable";
    applyStatusPill(el.metadataTagState, tagStyle, tagText);
    applyStatusPill(el.listMetadataPill, tagStyle, tagText);

    const findings = Array.isArray(metadata.findings) ? metadata.findings : [];
    const aiFindings = findings.filter((f) => f.is_ai_tag);

    let headline = "Yapay zekâ etiketi bulunamadı (gerçeklik kanıtı değildir).";
    if (metadata.tag_state === "found") {
      const sampleVal = aiFindings[0] && aiFindings[0].value ? ` (${aiFindings[0].value})` : "";
      headline = `Dosya bilgisinde yapay zekâ etiketi bulundu${sampleVal}.`;
    } else if (metadata.tag_state === "unreadable") {
      headline = "Dosya içindeki metadata bloğu bozuk veya okunamadı.";
    }
    el.metadataHeadline.textContent = headline;
    el.listMetadataSummary.textContent = headline;

    el.metadataSummary.textContent = `Okunan alan: ${findings.length} · AI etiketi eşleşmesi: ${aiFindings.length}`;
    const msgParts = [];
    if (metadata.message) msgParts.push(metadata.message);
    if (metadata.error_detail) msgParts.push(`Teknik detay: ${metadata.error_detail}`);
    el.metadataMessage.textContent = msgParts.join(" ");

    clearChildren(el.metadataFindingsBody);
    if (findings.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.style.color = "var(--text-muted)";
      td.style.textAlign = "center";
      td.textContent =
        metadata.tag_state === "unreadable"
          ? "Metadata bloğu bozuk veya okunamadı."
          : "Dosyada kayıtlı metadata alanı bulunamadı.";
      tr.appendChild(td);
      el.metadataFindingsBody.appendChild(tr);
      return;
    }

    findings.forEach((item) => {
      const tr = document.createElement("tr");
      if (item.is_ai_tag) {
        tr.className = "metadata-ai-row";
      }
      [item.source, item.field, item.value, item.is_ai_tag ? "Evet (AI etiketi)" : "Hayır"].forEach((val) => {
        const td = document.createElement("td");
        td.textContent = String(val);
        tr.appendChild(td);
      });
      el.metadataFindingsBody.appendChild(tr);
    });
  }

  function drawPersonBoxes(imageInfo, persons) {
    const canvas = el.personCanvas;
    const wrapper = canvas.parentElement || el.detailSection;
    const prepared = prepareImageCanvas(canvas, wrapper, imageInfo);
    if (!prepared) {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      canvas.width = 360;
      canvas.height = 110;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#c4b3bd";
      ctx.font = "13px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillText("Önizleme görseli hazır değil.", 16, 60);
      return;
    }

    const { ctx, scale } = prepared;
    (persons || []).forEach((person) => {
      const isActive = highlightedPersonId === person.id;
      drawLabeledBox(ctx, person.bbox, scale, {
        label: `#${person.id}`,
        color: isActive ? "#f3e2bf" : "#b58b55",
        lineWidth: isActive ? 3.5 : 2,
        fillColor: isActive ? "rgba(228, 201, 149, 0.16)" : null,
      });

      if (Array.isArray(person.face_bbox) && person.face_bbox.length === 4) {
        const [fx1, fy1, fx2, fy2] = person.face_bbox;
        ctx.save();
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#f0e5d6";
        ctx.strokeRect(fx1 * scale, fy1 * scale, (fx2 - fx1) * scale, (fy2 - fy1) * scale);
        ctx.restore();
      }
    });
  }

  function formatAge(ageEstimate) {
    if (!ageEstimate) return "Tahmin yok (yüz görünmüyor/belirsiz)";
    const hasPoint = ageEstimate.estimated_age !== null && ageEstimate.estimated_age !== undefined;
    const hasRange = ageEstimate.range_min !== null && ageEstimate.range_max !== null;
    if (hasPoint && hasRange) {
      return `~${Math.round(ageEstimate.estimated_age)} yaş (${ageEstimate.range_min}–${ageEstimate.range_max})`;
    }
    if (hasRange) return `${ageEstimate.range_min}–${ageEstimate.range_max} yaş`;
    if (hasPoint) return `~${Math.round(ageEstimate.estimated_age)} yaş`;
    return "Tahmin yok";
  }

  function updateActiveRowHighlight(personId) {
    highlightedPersonId = personId;
    const rows = el.personsTableBody.querySelectorAll("tr[data-person-id]");
    rows.forEach((row) => {
      const id = Number(row.getAttribute("data-person-id"));
      row.classList.toggle("person-row-active", id === highlightedPersonId);
    });
    if (lastAnalysisData && activeDetailKey === "person") {
      drawPersonBoxes(lastAnalysisData.image_info, lastAnalysisData.persons);
    }
  }

  function renderPersons(data) {
    let pillStatus = "ok";
    let pillText = "Tespit edilen kişi: 0";
    let headline = "Görüntüde kişi tespit edilmedi.";

    if (data.person_count === null || data.person_count === undefined) {
      pillStatus = data.person_detection_status || "unavailable";
      pillText = "Kişi tespiti yapılamadı (null)";
      headline = "Kişi tespiti modülü şu an mevcut değil veya hata verdi.";
    } else if (data.person_count > 0) {
      pillStatus = "ok";
      pillText = `Tespit edilen kişi: ${data.person_count}`;
      headline = `Görüntüde ${data.person_count} kişi tespit edildi. Yaş tahminleri yalnızca görünür yüzler için yaklaşıktır.`;
    }

    applyStatusPill(el.personCountBadge, pillStatus, pillText);
    el.personHeadline.textContent = headline;
    applyStatusPill(el.listPersonPill, pillStatus, pillText);
    el.listPersonSummary.textContent = headline;

    if (activeDetailKey === "person") {
      drawPersonBoxes(data.image_info, data.persons);
    }

    clearChildren(el.personsTableBody);

    const hasPersons = Array.isArray(data.persons) && data.persons.length > 0;
    el.personInteractHint.classList.toggle("d-none", !hasPersons);

    if (!hasPersons) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.style.color = "var(--text-muted)";
      td.style.textAlign = "center";
      td.textContent =
        data.person_count === null
          ? "Kişi tespit modülü şu an mevcut değil veya hata verdi."
          : "Görüntüde kişi tespit edilmedi.";
      tr.appendChild(td);
      el.personsTableBody.appendChild(tr);
      return;
    }

    data.persons.forEach((person) => {
      const tr = document.createElement("tr");
      tr.className = "person-row";
      tr.tabIndex = 0;
      tr.setAttribute("data-person-id", String(person.id));
      tr.addEventListener("mouseenter", () => updateActiveRowHighlight(person.id));
      tr.addEventListener("mouseleave", () => updateActiveRowHighlight(null));
      tr.addEventListener("click", () => {
        const nextId = highlightedPersonId === person.id ? null : person.id;
        updateActiveRowHighlight(nextId);
      });
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          const nextId = highlightedPersonId === person.id ? null : person.id;
          updateActiveRowHighlight(nextId);
        }
      });

      const cells = [
        `#${person.id}`,
        `${person.detection_score.toFixed(2)} (%${Math.round(person.detection_score * 100)})`,
        formatAge(person.age_estimate),
        STATUS_LABELS[person.age_status] || person.age_status,
      ];
      cells.forEach((val) => {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      });
      el.personsTableBody.appendChild(tr);
    });
  }

  function buildErrorHint(status, errorCode, message) {
    const lowerMsg = (message || "").toLowerCase();
    if (status === 400 || errorCode === "INVALID_IMAGE") {
      if (
        lowerMsg.includes("sahte görüntü") ||
        lowerMsg.includes("düz metin") ||
        lowerMsg.includes("olarak algılandı")
      ) {
        return "Neden reddedildi: Sistem dosya uzantısına değil, dosyanın ikili başlık imzasına (magic bytes) ve gerçek içeriğine bakar. Bir metin veya belge dosyasının uzantısını .png/.jpg/.gif yapmak onu gerçek görüntüye dönüştürmez.";
      }
      if (lowerMsg.includes("bozuk") || lowerMsg.includes("kesilmiş")) {
        return "Neden reddedildi: Dosya başlığı görüntü imzası taşısa bile iç veri yapısı bozulmuş, eksik indirilmiş veya sahte başlık eklenmiş. Orijinal ve eksiksiz bir JPEG, PNG veya GIF dosyası yükleyin.";
      }
      return "Öneri: Dosyanın bozuk olmadığından ve gerçek bir JPEG, PNG veya GIF görüntüsü olduğundan emin olun.";
    }
    if (status === 413 || errorCode === "FILE_TOO_LARGE" || errorCode === "IMAGE_RESOLUTION_EXCEEDED") {
      return "Öneri: 10 MB boyut ve 20 megapiksel çözünürlük sınırının altında bir görüntü seçin.";
    }
    if (status === 415 || errorCode === "UNSUPPORTED_MEDIA_TYPE") {
      if (lowerMsg.includes("sahte uzantılı")) {
        return "Neden reddedildi: Dosyanın uzantısı izinli bir görüntü gibi görünse de gerçek formatı desteklenmiyor. Görüntüyü gerçek bir dönüştürücüyle JPEG, PNG veya GIF formatına çevirerek yükleyin.";
      }
      return "Öneri: Yalnızca JPEG, PNG veya GIF formatında bir görüntü yükleyin.";
    }
    return "Öneri: Servis durumunu kontrol edip 'Tekrar Dene' düğmesiyle işlemi yeniden başlatabilirsiniz.";
  }

  async function runAnalysis() {
    if (!selectedFile) return;
    hideError();
    hideInfo();
    setLoading(true);

    if (activeAbortController) {
      activeAbortController.abort();
    }
    activeAbortController = new AbortController();

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
        signal: activeAbortController.signal,
      });

      const body = await response.json().catch(() => null);

      if (!response.ok) {
        const code = body && body.error_code ? body.error_code : `HTTP_${response.status}`;
        const msg =
          (body && body.message) ||
          `İstek reddedildi (HTTP ${response.status}). Lütfen geçerli bir görüntü deneyin.`;
        const detail = body && body.detail ? `Teknik kanıt (${code}): ${body.detail}` : `Kod: ${code}`;
        const hint = buildErrorHint(response.status, code, msg);
        const allowRetry = response.status >= 500;
        showError(msg, detail, hint, allowRetry);
        return;
      }

      lastAnalysisData = body;
      highlightedPersonId = null;
      renderWarnings(body);
      renderOverallSummary(body);
      renderClassical(body.classical, body.image_info);
      renderAIModels(body.ai_models);
      renderMetadata(body.metadata);
      renderPersons(body);
      lastRawJson = JSON.stringify(body, null, 2);
      el.rawJsonOutput.textContent = lastRawJson;
      navigateTo("#/rapor", false);
    } catch (err) {
      if (err && err.name === "AbortError") {
        showInfo("Analiz isteği kullanıcı tarafından iptal edildi.");
        return;
      }
      showError(
        "Sunucuya bağlanılamadı.",
        "API servisine erişilemedi veya ağ bağlantısı kesildi.",
        "Öneri: Sunucunun çalıştığını doğrulayın (GET /health) ve 'Tekrar Dene' ile yeniden deneyin.",
        true
      );
    } finally {
      activeAbortController = null;
      setLoading(false);
    }
  }

  async function loadSystemStatus() {
    el.refreshStatusBtn.disabled = true;
    try {
      const [healthResp, modulesResp] = await Promise.all([
        fetch("/health"),
        fetch("/api/modules"),
      ]);
      if (!healthResp.ok) throw new Error(`HTTP ${healthResp.status}`);
      const health = await healthResp.json();
      applyStatusPill(
        el.healthBadge,
        health.status === "ok" ? "ok" : "error",
        `Servis: ${health.status} (${health.version})`
      );
      el.versionFooter.textContent = `${health.service} · v${health.version}`;

      if (modulesResp.ok) {
        const modulesData = await modulesResp.json();
        renderModuleBar(modulesData);
      }
    } catch (_err) {
      applyStatusPill(el.healthBadge, "error", "Servis erişilemiyor");
      applyStatusPill(el.modulesSummaryBadge, "error", "Durum alınamadı");
      el.systemOverallChip.textContent = "Genel durum: bağlantı hatası";
    } finally {
      el.refreshStatusBtn.disabled = false;
    }
  }

  // Event listeners
  el.selectFileBtn.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (ev) => {
    if ((ev.key === "Enter" || ev.key === " ") && ev.target === el.dropzone) {
      ev.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (file) handleSelectedFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      el.dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      el.dropzone.classList.remove("drag-over");
    });
  });

  el.dropzone.addEventListener("drop", (ev) => {
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleSelectedFile(file);
  });

  el.analyzeBtn.addEventListener("click", runAnalysis);
  el.retryBtn.addEventListener("click", runAnalysis);
  el.clearBtn.addEventListener("click", resetPreview);
  el.newAnalysisBtn.addEventListener("click", resetPreview);
  el.refreshStatusBtn.addEventListener("click", loadSystemStatus);
  el.cancelBtn.addEventListener("click", () => {
    if (activeAbortController) {
      activeAbortController.abort();
    }
  });

  window.addEventListener("hashchange", applyRoute);

  window.addEventListener("resize", () => {
    if (!lastAnalysisData || !activeDetailKey) return;
    if (resizeTimeoutId !== null) clearTimeout(resizeTimeoutId);
    resizeTimeoutId = setTimeout(() => {
      if (activeDetailKey === "forgery") {
        drawClassicalRegions(lastAnalysisData.image_info, lastAnalysisData.classical.findings);
      } else if (activeDetailKey === "person") {
        drawPersonBoxes(lastAnalysisData.image_info, lastAnalysisData.persons);
      }
    }, 120);
  });

  el.copyJsonBtn.addEventListener("click", async (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (!lastRawJson || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(lastRawJson);
      el.copyJsonBtn.textContent = "Kopyalandı";
      setTimeout(() => {
        el.copyJsonBtn.textContent = "JSON Kopyala";
      }, 1500);
    } catch (_err) {
      // Clipboard API unavailable in non-HTTPS contexts
    }
  });

  el.downloadJsonBtn.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (!lastRawJson) return;
    const idPrefix = lastAnalysisData && lastAnalysisData.analysis_id ? lastAnalysisData.analysis_id.slice(0, 8) : "rapor";
    const blob = new Blob([lastRawJson], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `analiz-${idPrefix}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  applyRoute();
  void loadSystemStatus();
})();
