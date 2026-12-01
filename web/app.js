// Brain Tumor MRI Classifier — web UI logic.
// Works served by the FastAPI app (same origin) and standalone
// (API base falls back to http://127.0.0.1:8000).
const API_BASE = ["8000", ""].includes(window.location.port) && window.location.protocol.startsWith("http")
  ? "" : "http://127.0.0.1:8000";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const previewEmpty = document.getElementById("previewEmpty");
const gradcamImg = document.getElementById("gradcamImg");
const gradcamStack = document.getElementById("gradcamStack");
const gradcamBaseImg = document.getElementById("gradcamBaseImg");
const heatmapOverlayImg = document.getElementById("heatmapOverlayImg");
const gradcamEmpty = document.getElementById("gradcamEmpty");
const gradcamTitle = document.getElementById("gradcamTitle");
const downloadGradcam = document.getElementById("downloadGradcam");
const opacityWrap = document.getElementById("opacityWrap");
const opacitySlider = document.getElementById("opacitySlider");
const opacityVal = document.getElementById("opacityVal");
const methodSelect = document.getElementById("methodSelect");
const targetSelect = document.getElementById("targetSelect");
const ttaCheck = document.getElementById("ttaCheck");
const sampleBar = document.getElementById("sampleBar");
const sampleButtons = document.getElementById("sampleButtons");
const predictBtn = document.getElementById("predictBtn");
const explainBtn = document.getElementById("explainBtn");
const clearBtn = document.getElementById("clearBtn");
const statusEl = document.getElementById("status");
const resultCard = document.getElementById("resultCard");
const modelBadge = document.getElementById("modelBadge");
const metaChip = document.getElementById("metaChip");
const lowConfWarn = document.getElementById("lowConfWarn");

let selectedFile = null;
let previewObjectUrl = null;

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    const arch = data.model_name ? ` (${data.model_name})` : "";
    if (data.trained_model) {
      modelBadge.textContent = `✓ Trained model loaded${arch}`;
      modelBadge.className = "badge badge-ok";
    } else {
      modelBadge.textContent = "⚠ Untrained model (no checkpoint)";
      modelBadge.className = "badge badge-warn";
    }
    if (data.samples_available) {
      loadSamples();
    }
  } catch {
    modelBadge.textContent = "API unreachable — is uvicorn running?";
    modelBadge.className = "badge badge-warn";
  }
}

async function loadSamples() {
  try {
    const res = await fetch(`${API_BASE}/samples`);
    const data = await res.json();
    const items = data.samples || [];
    if (!items.length) return;
    sampleBar.hidden = false;
    sampleButtons.innerHTML = items.map((s) =>
      `<button type="button" class="sample-btn" data-url="${escapeHtml(s.url)}" data-name="${escapeHtml(s.filename)}">${escapeHtml(s.label)}</button>`
    ).join("");
    sampleButtons.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        statusEl.textContent = `Loading sample ${btn.dataset.name}…`;
        const resp = await fetch(`${API_BASE}${btn.dataset.url}`);
        const blob = await resp.blob();
        setFile(new File([blob], btn.dataset.name, { type: "image/jpeg" }));
      });
    });
  } catch {
    // Sample bar stays hidden if /samples fails.
  }
}

function resetGradcamView() {
  gradcamImg.hidden = true;
  gradcamStack.hidden = true;
  gradcamEmpty.hidden = false;
  opacityWrap.hidden = true;
  downloadGradcam.hidden = true;
  gradcamTitle.textContent = "Grad-CAM explanation";
}

function setFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    statusEl.textContent = "Please choose an image file (JPG/PNG).";
    return;
  }
  selectedFile = file;
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = URL.createObjectURL(file);
  previewImg.src = previewObjectUrl;
  previewImg.hidden = false;
  previewEmpty.hidden = true;
  resetGradcamView();
  predictBtn.disabled = false;
  explainBtn.disabled = false;
  statusEl.textContent = `Selected: ${file.name}`;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragover", "dragenter"].forEach((ev) => dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); dropzone.classList.remove("drag");
}));
dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

opacitySlider.addEventListener("input", () => {
  const val = Number(opacitySlider.value);
  opacityVal.textContent = `${val}%`;
  heatmapOverlayImg.style.opacity = String(val / 100);
});

function showResult(data) {
  resultCard.hidden = false;
  document.getElementById("predLabel").textContent = data.label || data.predicted_class;
  document.getElementById("predDesc").textContent =
    data.predicted_class === "notumor"
      ? "No tumor visible in this MRI slice."
      : `Model prediction — confirm with a qualified clinician.`;
  const pct = (data.confidence * 100).toFixed(1);
  document.getElementById("predConf").textContent = `${pct}%`;
  document.getElementById("confBar").style.width = `${pct}%`;

  const metaParts = [];
  if (data.model_name) metaParts.push(data.model_name);
  if (data.inference_ms != null) metaParts.push(`${data.inference_ms} ms`);
  if (data.entropy != null) metaParts.push(`entropy ${data.entropy}`);
  if (data.tta) metaParts.push("TTA");
  if (metaParts.length) {
    metaChip.textContent = metaParts.join(" · ");
    metaChip.hidden = false;
  } else {
    metaChip.hidden = true;
  }

  const probs = data.all_probabilities || data.top_predictions || [];
  document.getElementById("top3").innerHTML = probs.map((t) => `
    <div class="top-row"><span>${escapeHtml(t.label)}</span>
      <div class="bar"><div class="bar-fill" style="width:${(t.confidence * 100).toFixed(1)}%"></div></div>
      <span>${(t.confidence * 100).toFixed(1)}%</span></div>`).join("");
  lowConfWarn.hidden = !(data.trained_model && data.low_confidence);
  document.getElementById("trainedWarn").hidden = !!data.trained_model;
  if (data.warning) statusEl.textContent = data.warning;
}

async function callApi(endpoint) {
  if (!selectedFile) return;
  statusEl.textContent = "Analysing…";
  predictBtn.disabled = true; explainBtn.disabled = true;
  const form = new FormData();
  form.append("file", selectedFile);

  const params = new URLSearchParams();
  if (endpoint === "/predict" && ttaCheck.checked) {
    params.set("tta", "true");
  } else if (endpoint === "/predict-explain") {
    params.set("method", methodSelect.value);
    if (targetSelect.value) params.set("target_class", targetSelect.value);
  }
  const qs = params.toString() ? `?${params.toString()}` : "";

  try {
    const res = await fetch(`${API_BASE}${endpoint}${qs}`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    showResult(data);
    if (data.heatmap_png_base64 && previewObjectUrl) {
      gradcamBaseImg.src = previewObjectUrl;
      heatmapOverlayImg.src = `data:image/png;base64,${data.heatmap_png_base64}`;
      heatmapOverlayImg.style.opacity = String(Number(opacitySlider.value) / 100);
      gradcamStack.hidden = false;
      gradcamImg.hidden = true;
      gradcamEmpty.hidden = true;
      opacityWrap.hidden = false;
    } else if (data.gradcam_png_base64) {
      gradcamImg.src = `data:image/png;base64,${data.gradcam_png_base64}`;
      gradcamImg.hidden = false;
      gradcamStack.hidden = true;
      gradcamEmpty.hidden = true;
    }
    if (data.gradcam_png_base64) {
      downloadGradcam.href = `data:image/png;base64,${data.gradcam_png_base64}`;
      downloadGradcam.hidden = false;
      const m = data.method === "gradcam++" ? "Grad-CAM++" : "Grad-CAM";
      gradcamTitle.textContent = data.gradcam_class
        ? `${m} (${data.gradcam_class})`
        : `${m} explanation`;
    }
    statusEl.textContent = data.warning || "Done.";
    checkHealth();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    predictBtn.disabled = false; explainBtn.disabled = false;
  }
}

predictBtn.addEventListener("click", () => callApi("/predict"));
explainBtn.addEventListener("click", () => callApi("/predict-explain"));
clearBtn.addEventListener("click", () => {
  selectedFile = null; fileInput.value = "";
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  previewImg.removeAttribute("src");
  previewImg.hidden = true; previewEmpty.hidden = false;
  resetGradcamView();
  resultCard.hidden = true; statusEl.textContent = "";
  predictBtn.disabled = true; explainBtn.disabled = true;
});

checkHealth();
