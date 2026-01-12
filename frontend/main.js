// frontend/main.js
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const fileNameDisplay = document.getElementById("fileNameDisplay");
const analyzeBtn = document.getElementById("analyzeBtn");
const btnText = analyzeBtn.querySelector('.btn-text');
const loadingSpinner = analyzeBtn.querySelector('.loading-spinner');
const analysisSection = document.getElementById("analysisSection");
const mediaContainer = document.getElementById("mediaContainer");
const verdictBadge = document.getElementById("verdictBadge");
const resultDiv = document.getElementById("result");

let selectedFile = null;
let currentMode = 'image'; // Default mode

// --- Mode Switcher Logic ---
document.querySelectorAll('.mode-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentMode = btn.dataset.mode;
    
    // Reset UI for new mode
    fileNameDisplay.textContent = currentMode === 'image' ? "Upload Image" : "Upload MP4 Video";
    fileInput.accept = currentMode === 'image' ? "image/*" : "video/mp4,video/x-m4v";
    analysisSection.classList.add('hidden');
    selectedFile = null;
    analyzeBtn.disabled = true;
    mediaContainer.innerHTML = "";
  });
});

// --- Drag & Drop ---
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
  dropZone.addEventListener(eventName, preventDefaults, false);
  document.body.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }

['dragenter', 'dragover'].forEach(eventName => {
  dropZone.addEventListener(eventName, () => dropZone.querySelector('.upload-label').classList.add('drag-active'), false);
});

['dragleave', 'drop'].forEach(eventName => {
  dropZone.addEventListener(eventName, () => dropZone.querySelector('.upload-label').classList.remove('drag-active'), false);
});

dropZone.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files), false);
fileInput.addEventListener("change", (e) => handleFiles(e.target.files));

function handleFiles(files) {
  if (files.length > 0) {
    selectedFile = files[0];
    fileNameDisplay.textContent = selectedFile.name;
    analyzeBtn.disabled = false;
    
    mediaContainer.innerHTML = ""; // Clear old content
    analysisSection.classList.add('hidden');
    verdictBadge.classList.add('hidden');

    if (currentMode === 'image') {
       const img = document.createElement("img");
       img.src = URL.createObjectURL(selectedFile);
       mediaContainer.appendChild(img);
    } else {
       const vid = document.createElement("video");
       vid.src = URL.createObjectURL(selectedFile);
       vid.controls = true;
       mediaContainer.appendChild(vid);
    }
  }
}

// --- Analysis Logic ---
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  // Loading State
  analyzeBtn.disabled = true;
  btnText.textContent = currentMode === 'image' ? "Scanning Image..." : "Analyzing Video Frames...";
  loadingSpinner.classList.remove('hidden');
  analysisSection.classList.remove('hidden');
  resultDiv.innerHTML = '<div class="result-summary">Initializing deep scan algorithms...</div>';
  verdictBadge.classList.add('hidden');

  const form = new FormData();
  form.append("file", selectedFile);

  // Choose Endpoint based on mode
  const endpoint = currentMode === 'image' ? "http://127.0.0.1:8000/predict" : "http://127.0.0.1:8000/predict_video";

  try {
    const res = await fetch(endpoint, { method: "POST", body: form });
    const data = await res.json();
    
    if (currentMode === 'image') {
        showImageResult(data);
    } else {
        showVideoResult(data);
    }
  } catch (err) {
    resultDiv.innerHTML = `<div class="result-summary" style="color: var(--accent-magenta);">Connection Error: ${err.message}</div>`;
  } finally {
    analyzeBtn.disabled = false;
    btnText.textContent = "Initiate Scan";
    loadingSpinner.classList.add('hidden');
  }
});

function showImageResult(data) {
  if (data.error) { resultDiv.innerHTML = `Error: ${data.error}`; return; }
  
  const isDeepfake = data.final_result === 'Deepfake';
  const accentColor = isDeepfake ? 'var(--accent-magenta)' : 'var(--accent-cyan)';
  const verdictClass = isDeepfake ? 'verdict-fake' : 'verdict-real';

  verdictBadge.textContent = data.final_result;
  verdictBadge.className = `verdict-badge ${verdictClass}`;
  verdictBadge.classList.remove('hidden');
  mediaContainer.querySelector('img').style.borderColor = accentColor;

  let html = `
    <div class="result-summary">
      <div class="summary-stat">Verdict: <span class="stat-value" style="color: ${accentColor}">${data.final_result}</span></div>
      <div class="summary-stat">Confidence: <span class="stat-value">${data.avg_fake_prob}</span></div>
      <div class="summary-stat">Faces: <span class="stat-value">${data.num_faces}</span></div>
    </div>`;

  data.detections.forEach(d => {
    const faceIsFake = d.fake_prob > 0.5;
    html += `
      <div class="det-block ${faceIsFake ? 'is-fake' : 'is-real'}">
        <div class="det-info">
          <span class="face-id">Face ID: ${d.face_id}</span>
          <div class="face-scores">Fake: <b>${d.fake_prob}</b> | Real: ${d.real_prob}</div>
        </div>
        ${d.heatmap_path ? `<a href="http://127.0.0.1:8000/${d.heatmap_path}" target="_blank" class="heatmap-link">View X-Ray</a>` : ''}
      </div>`;
  });
  resultDiv.innerHTML = html;
}

function showVideoResult(data) {
    if (data.error) { resultDiv.innerHTML = `Error: ${data.error}`; return; }

    const isDeepfake = data.final_result === 'Deepfake';
    const accentColor = isDeepfake ? 'var(--accent-magenta)' : 'var(--accent-cyan)';
    
    verdictBadge.textContent = `${data.final_result} VIDEO`;
    verdictBadge.className = `verdict-badge ${isDeepfake ? 'verdict-fake' : 'verdict-real'}`;
    verdictBadge.classList.remove('hidden');
    mediaContainer.querySelector('video').style.borderColor = accentColor;

    let html = `
    <div class="result-summary">
      <div class="summary-stat">Video Verdict: <span class="stat-value" style="color: ${accentColor}">${data.final_result}</span></div>
      <div class="summary-stat">Fake Frames: <span class="stat-value">${data.fake_percentage}%</span></div>
      <div class="summary-stat">Analyzed: <span class="stat-value">${data.total_frames_analyzed} frames</span></div>
    </div>
    <div class="result-summary"><h4>Frame Analysis Timeline:</h4><div style="display: flex; gap: 4px; flex-wrap: wrap;">`;
    
    data.frame_details.forEach(f => {
        const color = f.verdict === 'Deepfake' ? 'var(--accent-magenta)' : 'var(--accent-cyan)';
        html += `<div title="Time: ${f.frame_time_sec}s" style="width: 15px; height: 15px; background: ${color}; border-radius: 2px;"></div>`;
    });
    html += `</div></div>`;
    resultDiv.innerHTML = html;
}