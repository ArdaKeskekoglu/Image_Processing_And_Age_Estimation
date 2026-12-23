(() => {
  "use strict";

  const MAX_RECOMMENDED_BYTES = 10 * 1024 * 1024;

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
    modulesSummaryBadge: document.getElementById("modulesSummaryBadge"),
    moduleStatusBar: document.getElementById("moduleStatusBar"),
    refreshStatusBtn: document.getElementById("refreshStatusBtn"),
    uploadSection: document.getElementById("uploadSection"),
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
    analysisMetaBadge: document.getElementById("analysisMetaBadge"),
    warningsList: document.getElementById("warningsList"),
    resultsSection: document.getElementById("resultsSection"),
    classicalStatus: document.getElementById("classicalStatus"),
    classicalMeta: document.getElementById("classicalMeta"),
    classicalCanvasWrapper: document.getElementById("classicalCanvasWrapper"),
    classicalCanvas: document.getElementById("classicalCanvas"),
    classicalMessage: document.getElementById("classicalMessage"),
    classicalFindings: document.getElementById("classicalFindings"),
    aiModelsContainer: document.getElementById("aiModelsContainer"),
    metadataStatus: document.getElementById("metadataStatus"),
    metadataTagState: document.getElementById("metadataTagState"),
    metadataSummary: document.getElementById("metadataSummary"),
    metadataMessage: document.getElementById("metadataMessage"),
    metadataFindingsBody: document.getElementById("metadataFindingsBody"),
    personCountBadge: document.getElementById("personCountBadge"),
    personCanvas: document.getElementById("personCanvas"),
    personInteractHint: document.getElementById("personInteractHint"),
    personsTableBody: document.getElementById("personsTableBody"),
    rawJsonOutput: document.getElementById("rawJsonOutput"),
    copyJsonBtn: document.getElementById("copyJsonBtn"),
  };

  let selectedFile = null;
  let previewObjectUrl = null;
  let lastRawJson = "";
  let lastAnalysisData = null;
  let highlightedPersonId = null;
  let activeAbortController = null;
  let elapsedIntervalId = null;
  let resizeTimeoutId = null;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function applyStatusPill(node, status, customText) {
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
    el.previewPlaceholder.textContent = "Seçilen görüntünün önizlemesi burada gösterilir.";
    el.previewMeta.textContent = "";
    el.selectedFileText.textContent = "Henüz dosya seçilmedi.";
    el.gifNotice.classList.add("d-none");
    el.sizeWarningNotice.classList.add("d-none");
    el.warningsSection.classList.add("d-none");
    el.resultsSection.classList.add("d-none");
    el.classicalCanvasWrapper.classList.add("d-none");
    el.personInteractHint.classList.add("d-none");
    el.rawJsonOutput.textContent = "";
    hideError();
    hideInfo();
    el.analyzeBtn.disabled = true;
    el.clearBtn.disabled = true;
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
    el.selectedFileText.textContent = `Seçilen dosya: ${file.name} (${formatBytes(file.size)})`;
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
      el.previewMeta.textContent = `${el.previewImage.naturalWidth} × ${el.previewImage.naturalHeight} px • ${formatBytes(file.size)}`;
    };
    el.previewImage.onerror = () => {
      el.previewImage.classList.add("d-none");
      el.previewPlaceholder.classList.remove("d-none");
      el.previewPlaceholder.textContent =
        "Tarayıcı bu dosyayı görüntü olarak önizleyemedi (bozuk veya uzantısı değiştirilmiş sahte bir dosya olabilir). 'Analizi Başlat' ile içerik doğrulaması ve ayrıntılı neden raporu alınabilir.";
      el.previewMeta.textContent = `${file.name} • ${formatBytes(file.size)}`;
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

    payload.modules.forEach((mod) => {
      const chip = document.createElement("div");
      chip.className = "module-chip";
      if (mod.detail) chip.title = mod.detail;

      const titleRow = document.createElement("div");
      titleRow.className = "module-chip-title";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = `${mod.user_stories.join("/")} • ${mod.owner}`;
      const badge = document.createElement("span");
      applyStatusPill(badge, mod.status, MODE_LABELS[mod.mode] || mod.status);
      titleRow.append(nameSpan, badge);

      const desc = document.createElement("div");
      desc.className = "text-secondary";
      desc.textContent = mod.display_name;

      chip.append(titleRow, desc);
      el.moduleStatusBar.appendChild(chip);
    });
  }

  function renderWarnings(data) {
    clearChildren(el.warningsList);
    const info = data.image_info;
    el.analysisMetaBadge.textContent = `ID: ${data.analysis_id.slice(0, 8)} • ${info.format} ${info.width}×${info.height}`;

    if (info.frame_policy_note) {
      el.gifNotice.classList.remove("d-none");
    }

    const items = Array.isArray(data.warnings) ? data.warnings : [];
    items.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      el.warningsList.appendChild(li);
    });
    el.warningsSection.classList.toggle("d-none", items.length === 0);
  }

  function computeCanvasScale(wrapper, imageWidth) {
    const availableW = Math.max(220, Math.min(480, (wrapper.clientWidth || 460) - 14));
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

    ctx.font = "bold 12px system-ui, sans-serif";
    const labelW = ctx.measureText(opts.label).width + 10;
    ctx.fillStyle = opts.color;
    ctx.fillRect(rx, Math.max(0, ry - 18), labelW, 18);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(opts.label, rx + 5, Math.max(13, ry - 5));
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
        color: "#d97706",
      });
    });
  }

  function renderClassical(classical, imageInfo) {
    applyStatusPill(el.classicalStatus, classical.status);
    const metaParts = [];
    if (classical.algorithm) metaParts.push(`Algoritma: ${classical.algorithm}`);
    if (classical.keypoint_count !== null && classical.keypoint_count !== undefined) {
      metaParts.push(`Özellik noktası: ${classical.keypoint_count}`);
    }
    if (classical.match_count !== null && classical.match_count !== undefined) {
      metaParts.push(`Eşleşme: ${classical.match_count}`);
    }
    el.classicalMeta.textContent = metaParts.join(" • ");
    el.classicalMessage.textContent = classical.message || classical.error_detail || "Ek açıklama yok.";
    drawClassicalRegions(imageInfo, classical.findings);

    clearChildren(el.classicalFindings);
    if (!classical.findings || classical.findings.length === 0) {
      const li = document.createElement("li");
      li.className = "text-secondary";
      li.textContent = "Raporlanan klasik bulgu yok.";
      el.classicalFindings.appendChild(li);
      return;
    }
    classical.findings.forEach((f, idx) => {
      const li = document.createElement("li");
      const extras = [];
      if (f.match_count !== null && f.match_count !== undefined) extras.push(`eşleşme: ${f.match_count}`);
      if (f.confidence !== null && f.confidence !== undefined) extras.push(`güven: ${f.confidence.toFixed(2)}`);
      const suffix = extras.length > 0 ? ` (${extras.join(", ")})` : "";
      li.textContent = `#${idx + 1}: ${f.description}${suffix}`;
      el.classicalFindings.appendChild(li);
    });
  }

  function renderAIModels(models) {
    clearChildren(el.aiModelsContainer);
    if (!models || models.length === 0) {
      const p = document.createElement("p");
      p.className = "small text-secondary mb-0";
      p.textContent = "Tanımlı AI modeli yok.";
      el.aiModelsContainer.appendChild(p);
      return;
    }

    models.forEach((model) => {
      const card = document.createElement("div");
      card.className = "ai-model-card";

      const head = document.createElement("div");
      head.className = "d-flex justify-content-between align-items-center gap-2 mb-1";
      const title = document.createElement("strong");
      title.className = "small";
      title.textContent = model.model_version ? `${model.name} (${model.model_version})` : model.name;
      const badge = document.createElement("span");
      applyStatusPill(badge, model.status);
      head.append(title, badge);
      card.appendChild(head);

      const details = document.createElement("div");
      details.className = "small text-secondary";
      const scoreText = model.score !== null && model.score !== undefined ? model.score.toFixed(3) : "—";
      const labelText = model.label || "—";
      const threshText = model.threshold !== null && model.threshold !== undefined ? ` | Eşik: ${model.threshold.toFixed(2)}` : "";
      details.textContent = `Skor: ${scoreText}${threshText} | Etiket: ${labelText}`;
      card.appendChild(details);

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
        card.appendChild(track);
      }

      if (model.score_meaning) {
        const meaning = document.createElement("div");
        meaning.className = "small text-secondary mt-1";
        meaning.textContent = model.score_meaning;
        card.appendChild(meaning);
      }
      if (model.error_detail) {
        const err = document.createElement("div");
        err.className = "small text-secondary mt-1";
        err.textContent = `Not: ${model.error_detail}`;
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

    const findings = Array.isArray(metadata.findings) ? metadata.findings : [];
    const aiCount = findings.filter((f) => f.is_ai_tag).length;
    el.metadataSummary.textContent = `Okunan alan: ${findings.length} • AI etiketi eşleşmesi: ${aiCount}`;

    const msgParts = [];
    if (metadata.message) msgParts.push(metadata.message);
    if (metadata.error_detail) msgParts.push(`Teknik detay: ${metadata.error_detail}`);
    el.metadataMessage.textContent = msgParts.join(" ");

    clearChildren(el.metadataFindingsBody);
    if (findings.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "text-secondary text-center";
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
    const wrapper = canvas.parentElement || el.resultsSection;
    const prepared = prepareImageCanvas(canvas, wrapper, imageInfo);
    if (!prepared) {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      canvas.width = 360;
      canvas.height = 120;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#59636e";
      ctx.font = "13px system-ui, sans-serif";
      ctx.fillText("Önizleme görseli hazır değil.", 16, 64);
      return;
    }

    const { ctx, scale } = prepared;
    (persons || []).forEach((person) => {
      const isActive = highlightedPersonId === person.id;
      drawLabeledBox(ctx, person.bbox, scale, {
        label: `#${person.id}`,
        color: isActive ? "#1d39c4" : "#2f54eb",
        lineWidth: isActive ? 3.5 : 2,
        fillColor: isActive ? "rgba(47, 84, 235, 0.14)" : null,
      });

      if (Array.isArray(person.face_bbox) && person.face_bbox.length === 4) {
        const [fx1, fy1, fx2, fy2] = person.face_bbox;
        ctx.save();
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#0b7285";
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
      return `~${Math.round(ageEstimate.estimated_age)} (${ageEstimate.range_min}–${ageEstimate.range_max})`;
    }
    if (hasRange) return `${ageEstimate.range_min}–${ageEstimate.range_max}`;
    if (hasPoint) return `~${Math.round(ageEstimate.estimated_age)}`;
    return "Tahmin yok";
  }

  function updateActiveRowHighlight(personId) {
    highlightedPersonId = personId;
    const rows = el.personsTableBody.querySelectorAll("tr[data-person-id]");
    rows.forEach((row) => {
      const id = Number(row.getAttribute("data-person-id"));
      row.classList.toggle("person-row-active", id === highlightedPersonId);
    });
    if (lastAnalysisData) {
      drawPersonBoxes(lastAnalysisData.image_info, lastAnalysisData.persons);
    }
  }

  function renderPersons(data) {
    if (data.person_count === null || data.person_count === undefined) {
      applyStatusPill(
        el.personCountBadge,
        data.person_detection_status || "unavailable",
        "Kişi tespiti yapılamadı (null)"
      );
    } else {
      applyStatusPill(el.personCountBadge, "ok", `Tespit edilen kişi sayısı: ${data.person_count}`);
    }

    drawPersonBoxes(data.image_info, data.persons);
    clearChildren(el.personsTableBody);

    const hasPersons = Array.isArray(data.persons) && data.persons.length > 0;
    el.personInteractHint.classList.toggle("d-none", !hasPersons);

    if (!hasPersons) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "text-secondary text-center";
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
      tr.setAttribute("data-person-id", String(person.id));
      tr.addEventListener("mouseenter", () => updateActiveRowHighlight(person.id));
      tr.addEventListener("mouseleave", () => updateActiveRowHighlight(null));
      tr.addEventListener("click", () => {
        const nextId = highlightedPersonId === person.id ? null : person.id;
        updateActiveRowHighlight(nextId);
      });

      const cells = [
        `#${person.id}`,
        person.detection_score.toFixed(2),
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
      if (lowerMsg.includes("sahte görüntü") || lowerMsg.includes("düz metin") || lowerMsg.includes("olarak algılandı")) {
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
        el.resultsSection.classList.add("d-none");
        el.warningsSection.classList.add("d-none");
        return;
      }

      lastAnalysisData = body;
      highlightedPersonId = null;
      renderWarnings(body);
      renderClassical(body.classical, body.image_info);
      renderAIModels(body.ai_models);
      renderMetadata(body.metadata);
      renderPersons(body);
      lastRawJson = JSON.stringify(body, null, 2);
      el.rawJsonOutput.textContent = lastRawJson;
      el.resultsSection.classList.remove("d-none");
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
      el.versionFooter.textContent = `${health.service} • ${health.version}`;

      if (modulesResp.ok) {
        const modulesData = await modulesResp.json();
        renderModuleBar(modulesData);
      }
    } catch (_err) {
      applyStatusPill(el.healthBadge, "error", "Servis erişilemiyor");
      applyStatusPill(el.modulesSummaryBadge, "error", "Durum alınamadı");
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
  el.refreshStatusBtn.addEventListener("click", loadSystemStatus);
  el.cancelBtn.addEventListener("click", () => {
    if (activeAbortController) {
      activeAbortController.abort();
    }
  });

  window.addEventListener("resize", () => {
    if (!lastAnalysisData) return;
    if (resizeTimeoutId !== null) clearTimeout(resizeTimeoutId);
    resizeTimeoutId = setTimeout(() => {
      drawClassicalRegions(lastAnalysisData.image_info, lastAnalysisData.classical.findings);
      drawPersonBoxes(lastAnalysisData.image_info, lastAnalysisData.persons);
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

  loadSystemStatus();
})();
