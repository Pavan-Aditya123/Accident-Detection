/**
 * National Highways AI Smart Accident Detection Control Center Frontend Application
 */

let state = {
    cameras: [],
    selectedCamera: null,
    selectedFile: null,
    sampleFilename: null,
    isSampleVideo: false,
    alerts: [],
    activeView: 'highway',
    map: null,                 // Highway CCTV Monitoring Map
    markers: {},               // Highway Camera Markers
    activeIncidents: {},       // Map of alert_id -> accidentResult object for active incident cards
    pendingAiResult: null,     // Transient AI result before NOTIFY POLICE is clicked
    selectedPoliceIncident: null, // Currently selected incident in Police dashboard
    selectedPoliceIncidentReportId: null, // Selected CEATC incident for one-report generation
    policeReportGenerating: false, // Prevents simultaneous PDF requests
    policeMap: null            // Police dashboard incident map
};

// Initialize application on DOM load
document.addEventListener('DOMContentLoaded', async () => {
    await fetchCameras();
    await fetchSampleVideos();
    initMap();
    renderCameraMatrix();
    await fetchAlerts();
    
    // Poll for alerts every 1.5 seconds to keep real-time sync across dashboards
    setInterval(fetchAlerts, 1500);
});

// View Switcher between Highway Authority and Police Control Room Dashboards
function switchDashboardView(view) {
    state.activeView = view;
    const highwayView = document.getElementById('view-highway-dashboard');
    const policeView = document.getElementById('view-police-dashboard');
    const btnHighway = document.getElementById('nav-btn-highway');
    const btnPolice = document.getElementById('nav-btn-police');

    // Reset all buttons to inactive state
    const inactiveClass = "px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 relative";

    if (view === 'highway') {
        highwayView.classList.remove('hidden');
        policeView.classList.add('hidden');

        btnHighway.className = "px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all bg-blue-600 text-white shadow-md shadow-blue-600/30";
        btnPolice.className = inactiveClass;

        if (state.map) {
            setTimeout(() => state.map.invalidateSize(), 100);
        }
        renderHighwayAlertsList();
        renderActiveIncidentCards();
    } else if (view === 'police') {
        highwayView.classList.add('hidden');
        policeView.classList.remove('hidden');

        btnPolice.className = "px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all bg-amber-600 text-white shadow-md shadow-amber-600/30 relative";
        btnHighway.className = inactiveClass;

        renderPoliceAlertsList();
        if (state.selectedPoliceIncident) {
            renderPoliceIncidentDetail(state.selectedPoliceIncident);
            if (state.policeMap) {
                setTimeout(() => state.policeMap.invalidateSize(), 100);
            }
        }
    }
    if (window.lucide) lucide.createIcons();
}

// Reset Entire Emergency Workflow via Backend Endpoint
async function resetDemoWorkflow() {
    if (!confirm("Are you sure you want to reset the demo? This will clear all active emergency alerts and reset dashboard states.")) {
        return;
    }

    try {
        const res = await fetch('/api/reset', { method: 'POST' });
        const data = await res.json();
        
        if (data.status === 'success') {
            // Reset camera statuses
            state.cameras.forEach(c => c.status = 'ONLINE');
            
            // Clear local states
            state.alerts = [];
            state.activeIncidents = {};
            state.pendingAiResult = null;
            state.selectedFile = null;
            state.sampleFilename = null;

            // Clear preview players & result containers
            const previewPlayer = document.getElementById('cctv-preview-player');
            if (previewPlayer) previewPlayer.src = '';
            document.getElementById('video-preview-wrapper').classList.add('hidden');
            document.getElementById('ai-result-container').innerHTML = '';
            document.getElementById('upload-filename-text').innerText = 'Click or Drag CCTV Video (.mp4 / .avi)';

            const btnAnalyze = document.getElementById('btn-analyze');
            btnAnalyze.disabled = true;
            btnAnalyze.className = "w-full py-3 px-4 rounded-xl text-xs font-bold uppercase tracking-wider flex items-center justify-center gap-2 transition-all bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700";

            // Refresh UI
            await fetchCameras();
            selectCamera('C03');
            updateAlertTelemetryStats();
            renderHighwayAlertsList();

            alert('✓ Demo environment successfully reset to initial state.');
        }
    } catch (err) {
        console.error('Error resetting demo:', err);
    }
}

// Fetch Demo Cameras from API
async function fetchCameras() {
    try {
        const res = await fetch('/api/cameras');
        const data = await res.json();
        if (data.status === 'success') {
            state.cameras = data.cameras;
            if (state.cameras.length > 0 && !state.selectedCamera) {
                state.selectedCamera = state.cameras.find(c => c.id === 'C03') || state.cameras[0];
            }
            updateCameraTelemetryStats();
        }
    } catch (err) {
        console.error('Error fetching cameras:', err);
    }
}

// Fetch Sample Test Videos from API
async function fetchSampleVideos() {
    try {
        const res = await fetch('/api/sample-videos');
        const data = await res.json();
        const container = document.getElementById('sample-video-buttons');
        if (!container) return;

        if (data.status === 'success' && data.samples.length > 0) {
            container.innerHTML = data.samples.map(s => {
                let badge = "";
                if (s.filename === '1.mp4') badge = " (Test Video 1)";
                if (s.filename === '5.mp4') badge = " (Test Video 5)";
                return `
                    <button onclick="selectSampleVideo('${s.filename}')" 
                        class="px-2.5 py-1.5 rounded-lg border border-slate-700 bg-slate-900/80 hover:border-blue-500 hover:bg-blue-600/10 text-xs text-slate-300 font-mono text-left transition-colors truncate flex items-center justify-between">
                        <span>📹 ${s.filename}</span>
                        <span class="text-[10px] text-blue-400">${badge}</span>
                    </button>
                `;
            }).join('');
        }
    } catch (err) {
        console.error('Error fetching sample videos:', err);
    }
}

// Initialize Highway Authority CCTV Map
function initMap() {
    const mapElement = document.getElementById('highway-map');
    if (!mapElement) return;

    state.map = L.map('highway-map', {
        center: [28.5, 77.2],
        zoom: 7,
        zoomControl: true
    });

    // Standard OpenStreetMap tile layer (no API key required)
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        maxZoom: 19
    }).addTo(state.map);

    // Add Camera Markers to Highway Map
    updateHighwayMapMarkers();

    if (state.selectedCamera) {
        selectCamera(state.selectedCamera.id);
    }
}

// Update Highway Map Camera Markers
function updateHighwayMapMarkers() {
    if (!state.map) return;

    state.cameras.forEach(cam => {
        const markerClass = cam.status.toLowerCase();
        const customIcon = L.divIcon({
            className: 'custom-camera-marker',
            html: `<div class="marker-pin ${markerClass}"></div><div style="margin-top: 36px;" class="bg-slate-900/90 text-[10px] font-bold text-slate-200 px-1.5 py-0.5 rounded border border-slate-700 shadow font-mono">${cam.id}</div>`,
            iconSize: [30, 42],
            iconAnchor: [15, 21]
        });

        if (state.markers[cam.id]) {
            state.markers[cam.id].setIcon(customIcon);
        } else {
            const marker = L.marker([cam.lat, cam.lng], { icon: customIcon }).addTo(state.map);
            marker.bindPopup(`
                <div class="p-2 text-slate-900">
                    <div class="font-bold text-sm">${cam.name} (${cam.highway})</div>
                    <div class="text-xs text-slate-600">${cam.location}</div>
                    <div class="mt-2 text-xs font-semibold text-emerald-600">Status: ${cam.status}</div>
                </div>
            `);

            marker.on('click', () => {
                selectCamera(cam.id);
            });

            state.markers[cam.id] = marker;
        }
    });
}

// Update Camera Drawer Details
function selectCamera(cameraId) {
    const cam = state.cameras.find(c => c.id === cameraId);
    if (!cam) return;
    
    state.selectedCamera = cam;
    
    document.getElementById('panel-camera-id').innerText = cam.name.toUpperCase();
    document.getElementById('panel-camera-highway').innerText = cam.highway;
    document.getElementById('panel-camera-location').innerText = cam.location;
    document.getElementById('panel-camera-coords').innerText = `${cam.lat.toFixed(4)}° N, ${cam.lng.toFixed(4)}° E`;

    const badge = document.getElementById('panel-camera-status-badge');
    if (cam.status === 'ACCIDENT') {
        badge.className = "px-2.5 py-1 rounded-full text-xs font-bold bg-rose-500/10 text-rose-400 border border-rose-500/30 flex items-center gap-1.5";
        badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-500"></span> ACCIDENT`;
    } else if (cam.status === 'PROCESSING') {
        badge.className = "px-2.5 py-1 rounded-full text-xs font-bold bg-amber-500/10 text-amber-400 border border-amber-500/30 flex items-center gap-1.5";
        badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-amber-400 animate-spin"></span> PROCESSING`;
    } else {
        badge.className = "px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 flex items-center gap-1.5";
        badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span> ONLINE`;
    }

    if (state.map) {
        state.map.flyTo([cam.lat, cam.lng], 9, { duration: 1.2 });
    }

    renderCameraMatrix();
}

// Render Camera Matrix Grid Cards
function renderCameraMatrix() {
    const container = document.getElementById('camera-matrix-grid');
    if (!container) return;

    container.innerHTML = state.cameras.map(cam => {
        const isSelected = state.selectedCamera && state.selectedCamera.id === cam.id;
        let border = isSelected ? "border-blue-500 bg-blue-950/20" : "border-slate-800 bg-slate-900/60 hover:border-slate-700";
        let statusColor = "bg-emerald-400";
        if (cam.status === 'ACCIDENT') statusColor = "bg-rose-500";
        if (cam.status === 'PROCESSING') statusColor = "bg-amber-400 animate-spin";
        if (cam.status === 'OFFLINE') statusColor = "bg-slate-500";

        return `
            <div onclick="selectCamera('${cam.id}')" class="p-3 rounded-xl border ${border} cursor-pointer transition-all flex flex-col justify-between space-y-2 group">
                <div class="flex items-center justify-between">
                    <span class="text-xs font-bold text-slate-200 group-hover:text-blue-400">${cam.id}</span>
                    <span class="w-2 h-2 rounded-full ${statusColor}"></span>
                </div>
                <div class="text-[11px] text-slate-400 font-medium truncate">${cam.highway}</div>
                <div class="text-[10px] text-slate-500 truncate">${cam.location}</div>
            </div>
        `;
    }).join('');
}

// File Upload Handler
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;

    state.selectedFile = file;
    state.sampleFilename = null;
    state.isSampleVideo = false;

    document.getElementById('upload-filename-text').innerText = `Selected: ${file.name}`;
    document.getElementById('selected-video-name').innerText = file.name;

    const previewPlayer = document.getElementById('cctv-preview-player');
    previewPlayer.src = URL.createObjectURL(file);
    document.getElementById('video-preview-wrapper').classList.remove('hidden');

    enableAnalyzeButton();
}

// Sample Video Select Handler
function selectSampleVideo(filename) {
    state.selectedFile = null;
    state.sampleFilename = filename;
    state.isSampleVideo = true;

    document.getElementById('upload-filename-text').innerText = `Sample: ${filename}`;
    document.getElementById('selected-video-name').innerText = filename;

    const previewPlayer = document.getElementById('cctv-preview-player');
    previewPlayer.src = `/samples/${filename}`;
    document.getElementById('video-preview-wrapper').classList.remove('hidden');

    enableAnalyzeButton();
}

function enableAnalyzeButton() {
    const btn = document.getElementById('btn-analyze');
    btn.disabled = false;
    btn.className = "w-full py-3 px-4 rounded-xl text-xs font-bold uppercase tracking-wider flex items-center justify-center gap-2 transition-all bg-blue-600 hover:bg-blue-500 text-white cursor-pointer shadow-lg shadow-blue-600/30 border border-blue-500";
}

// Trigger AI Model Inference
async function triggerAccidentAnalysis() {
    if (!state.selectedCamera) return;
    if (!state.selectedFile && !state.sampleFilename) return;

    const btn = document.getElementById('btn-analyze');
    btn.disabled = true;
    btn.innerHTML = `<i data-lucide="loader" class="w-4 h-4 animate-spin"></i> ANALYZING FOOTAGE...`;

    state.selectedCamera.status = 'PROCESSING';
    selectCamera(state.selectedCamera.id);

    const hudCard = document.getElementById('analysis-hud-card');
    hudCard.classList.remove('hidden');
    document.getElementById('ai-result-container').innerHTML = '';

    updateHudStep('hud-step-night', 'Processing...', 'text-amber-400');
    await new Promise(r => setTimeout(r, 600));
    updateHudStep('hud-step-night', '✓', 'text-emerald-400');

    updateHudStep('hud-step-accident', 'Processing...', 'text-amber-400');
    await new Promise(r => setTimeout(r, 700));
    updateHudStep('hud-step-accident', '✓', 'text-emerald-400');

    updateHudStep('hud-step-temporal', 'Verification in progress...', 'text-amber-400');

    const formData = new FormData();
    formData.append('camera_id', state.selectedCamera.id);
    formData.append('location', state.selectedCamera.location);

    if (state.selectedFile) {
        formData.append('file', state.selectedFile);
    } else if (state.sampleFilename) {
        formData.append('sample_filename', state.sampleFilename);
    }

    try {
        const res = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        const data = await res.json();
        hudCard.classList.add('hidden');

        if (data.status === 'success' && data.result) {
            renderAiResult(data.result);
        } else {
            alert('Analysis failed: ' + (data.detail || 'Unknown error'));
        }

    } catch (err) {
        console.error('Inference API Error:', err);
        hudCard.classList.add('hidden');
        alert('Video analysis pipeline encountered an error: ' + err.message);
    } finally {
        btn.disabled = false;
        btn.innerHTML = `<i data-lucide="play-circle" class="w-4 h-4"></i> ANALYZE FOR ACCIDENT`;
        lucide.createIcons();
    }
}

function updateHudStep(elementId, statusText, colorClass) {
    const el = document.getElementById(elementId);
    if (!el) return;
    const statusSpan = el.querySelector('.hud-status');
    statusSpan.className = `hud-status font-bold ${colorClass}`;
    statusSpan.innerText = statusText;
}

// Minimal HTML escaper for safe rendering of warning messages and report text.
function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// Resolve the first valid incident ID associated with a confirmed alert.
function getFirstIncidentIdForAlert(alertId) {
    if (!alertId || alertId === 'ALT-PENDING') return null;
    const alertObj = Array.isArray(state.alerts)
        ? state.alerts.find(a => a && (a.id === alertId || a.alert_id === alertId))
        : null;
    const ids = (alertObj && Array.isArray(alertObj.incident_ids))
        ? alertObj.incident_ids.filter(id => typeof id === 'string' && id.trim().length > 0)
        : [];
    return ids.length > 0 ? ids[0] : null;
}

// Safely render separate insufficient-evidence candidate counts from backend
// analysis results. These are never promoted to confirmed alerts, emergency
// notifications, or police reports.
function renderInsufficientEvidenceSummary(result) {
    const ceatc = (result && typeof result.ceatc_result === 'object' && result.ceatc_result !== null)
        ? result.ceatc_result
        : {};
    const singleCount = Number.isFinite(Number(ceatc.insufficient_single_vehicle))
        ? Math.max(0, Number(ceatc.insufficient_single_vehicle))
        : 0;
    const multiCount = Number.isFinite(Number(ceatc.insufficient_multi_vehicle))
        ? Math.max(0, Number(ceatc.insufficient_multi_vehicle))
        : 0;
    const totalCount = singleCount + multiCount;

    return `
        <div class="rounded-xl border border-slate-700 bg-slate-900/70 p-3 text-xs space-y-1.5" data-unverified-candidates="true">
            <div class="flex items-center justify-between">
                <span class="font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                    <i data-lucide="help-circle" class="w-3.5 h-3.5 text-slate-400"></i>
                    Unverified Candidates (Insufficient Evidence)
                </span>
                <span class="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-slate-800 text-slate-300 border border-slate-700">${totalCount} Total</span>
            </div>
            <div class="grid grid-cols-2 gap-2 text-[11px] text-slate-400">
                <div>Single-vehicle: <span class="font-mono font-bold text-slate-200">${singleCount}</span></div>
                <div>Multi-vehicle: <span class="font-mono font-bold text-slate-200">${multiCount}</span></div>
            </div>
            <p class="text-[10px] text-slate-500">Shown separately from confirmed accidents. Excluded from alerts, emergency notifications, and police reports.</p>
        </div>
    `;
}

// Safely render non-fatal analysis warnings (per-track errors and skipped
// invalid/degenerate bounding boxes). Kept visually distinct from severity
// badges, confirmed accidents, and fatal analysis failures.
function renderAnalysisWarnings(result) {
    const ceatc = (result && typeof result.ceatc_result === 'object' && result.ceatc_result !== null)
        ? result.ceatc_result
        : {};
    const errors = Array.isArray(ceatc.errors)
        ? ceatc.errors.map(e => String(e ?? '').trim()).filter(Boolean)
        : [];
    const rawSkipped = Number(ceatc.skipped_invalid_boxes);
    const skippedCount = Number.isFinite(rawSkipped) && rawSkipped > 0
        ? Math.floor(rawSkipped)
        : 0;

    if (errors.length === 0 && skippedCount === 0) {
        return '';
    }

    const skippedHtml = skippedCount > 0
        ? `<div class="text-[11px] text-amber-200/90">Skipped invalid/degenerate bounding boxes: <span class="font-mono font-bold">${skippedCount}</span></div>`
        : '';

    const errorsHtml = errors.length > 0
        ? `<ul class="list-disc list-inside space-y-0.5 text-[11px] text-amber-200/90 max-h-24 overflow-y-auto">${
            errors.map(err => `<li>${escapeHtml(err)}</li>`).join('')
        }</ul>`
        : '';

    return `
        <div class="rounded-xl border border-amber-500/40 bg-amber-950/20 p-3 text-xs space-y-1.5" data-analysis-warnings="true">
            <div class="flex items-center justify-between">
                <span class="font-bold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                    <i data-lucide="alert-circle" class="w-3.5 h-3.5 text-amber-400"></i>
                    Analysis Warnings (Non-Fatal)
                </span>
                <span class="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-amber-500/10 text-amber-300 border border-amber-500/30">Partial</span>
            </div>
            ${skippedHtml}
            ${errorsHtml}
            <p class="text-[10px] text-slate-400">Non-fatal analysis warnings. These do not indicate a confirmed accident or a system-wide failure.</p>
        </div>
    `;
}

// Render AI Inference Results Card
function renderAiResult(result) {
    const isAccident = result.accident_verified;

    if (state.selectedCamera) {
        state.selectedCamera.status = isAccident ? 'ACCIDENT' : 'ONLINE';
        selectCamera(state.selectedCamera.id);
        updateHighwayMapMarkers();
    }

    if (!isAccident) {
        state.pendingAiResult = null;
        const container = document.getElementById('ai-result-container');
        if (container) {
            container.innerHTML = `
                <div class="bg-emerald-950/30 border border-emerald-500/40 rounded-2xl p-5 shadow-2xl space-y-4">
                    <div class="flex items-center space-x-3 text-emerald-400 border-b border-emerald-500/20 pb-3">
                        <div class="w-10 h-10 rounded-xl bg-emerald-500/20 flex items-center justify-center border border-emerald-500/40">
                            <i data-lucide="check-circle-2" class="w-6 h-6"></i>
                        </div>
                        <div>
                            <h4 class="text-base font-black tracking-wide">✓ NO ACCIDENT DETECTED</h4>
                            <p class="text-xs text-emerald-300/80">CCTV video analysis completed without incidents.</p>
                        </div>
                    </div>

                    <div class="grid grid-cols-2 gap-2 text-xs bg-slate-900/80 p-3 rounded-xl border border-slate-800">
                        <div><span class="text-slate-500">Camera ID:</span> <span class="font-bold text-slate-200">${result.camera_id}</span></div>
                        <div><span class="text-slate-500">Highway:</span> <span class="font-bold text-slate-200">${state.selectedCamera.highway}</span></div>
                        <div><span class="text-slate-500">Location:</span> <span class="font-medium text-slate-300 truncate">${result.location}</span></div>
                        <div><span class="text-slate-500">Decision:</span> <span class="font-bold text-emerald-400">NORMAL TRAFFIC</span></div>
                    </div>

                    ${renderInsufficientEvidenceSummary(result)}
                    ${renderAnalysisWarnings(result)}

                    <div class="text-xs space-y-1.5">
                        <span class="text-slate-400 font-semibold">${result.use_ceatc ? 'ANNOTATED VIDEO EVIDENCE (CEATC)' : 'PROCESSED OUTPUT VIDEO STREAM'}:</span>
                        ${result.use_ceatc && result.annotated_video
                            ? `<div class="rounded-xl overflow-hidden border border-slate-800 bg-black aspect-video">
                                   <video src="${result.annotated_video}" controls autoplay muted class="w-full h-full object-contain"></video>
                               </div>`
                            : `<div class="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs font-semibold text-amber-300">
                                   ANNOTATED VIDEO UNAVAILABLE — no annotated CEATC evidence file is associated with this analysis.
                               </div>`}
                        <div class="flex flex-wrap gap-2">
                            <button onclick="openWatchVideoModal('${result.annotated_video || result.output_video}', '${result.alert_id || result.camera_id || 'AI-RESULT'}', 'ANNOTATED VIDEO EVIDENCE (CEATC)')" ${result.use_ceatc && result.annotated_video ? '' : 'disabled'} class="py-2 px-3 rounded-lg bg-blue-700 hover:bg-blue-600 text-xs font-bold text-white border border-blue-500 ${result.use_ceatc && result.annotated_video ? '' : 'opacity-50 cursor-not-allowed'}">WATCH ANNOTATED VIDEO</button>
                            <button onclick="openWatchVideoModal('${result.original_video || result.output_video}', '${result.alert_id || result.camera_id || 'AI-RESULT'}', 'ORIGINAL CCTV VIDEO FOOTAGE')" class="py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700">WATCH ORIGINAL VIDEO</button>
                        </div>
                    </div>
                </div>
            `;
        }
    } else {
        // Store transient result until SEND ALERT is clicked
        state.pendingAiResult = result;
        renderActiveIncidentCards();
    }

    updateCameraTelemetryStats();
    lucide.createIcons();
}

// Helper for logging video source & state telemetry
function logVideoState(videoEl, label) {
    if (!videoEl) return;
    console.log(`[VIDEO TELEMETRY] ${label} -> SOURCE: currentSrc="${videoEl.currentSrc}", src="${videoEl.src}"`);
    console.log(`[VIDEO TELEMETRY] ${label} -> STATE: currentTime=${videoEl.currentTime}, duration=${videoEl.duration}, paused=${videoEl.paused}, readyState=${videoEl.readyState}`);
}

// Render Active Incident Cards linked with alert_id (DOM-preserving to prevent video reset during polling)
function renderActiveIncidentCards() {
    const container = document.getElementById('ai-result-container');
    if (!container) return;

    // Active unacknowledged by police alert IDs from state.alerts
    const activeAlertIds = new Set(state.alerts.filter(a => !a.police_acknowledged).map(a => a.id || a.alert_id));

    // Purge any activeIncident whose alert_id has been police acknowledged!
    Object.keys(state.activeIncidents).forEach(alertId => {
        if (!activeAlertIds.has(alertId)) {
            delete state.activeIncidents[alertId];
        }
    });

    const incidentKeys = Object.keys(state.activeIncidents);

    // Remove any DOM card for alerts that are no longer active/unacknowledged
    const existingCards = container.querySelectorAll('[data-alert-card="true"]');
    existingCards.forEach(cardEl => {
        const cardAlertId = cardEl.getAttribute('data-alert-id');
        if (cardAlertId && !state.activeIncidents[cardAlertId]) {
            cardEl.remove();
        }
    });

    // If pending result is gone, remove pending card
    const pendingCardEl = document.getElementById('pending-ai-result-card');
    if (!state.pendingAiResult && pendingCardEl) {
        pendingCardEl.remove();
    }

    // If no active cards and no pending result, check camera status and clean up if needed
    if (incidentKeys.length === 0 && !state.pendingAiResult) {
        if (state.selectedCamera && state.selectedCamera.status === 'ACCIDENT') {
            const camHasUnackAlert = state.alerts.some(a => !a.acknowledged && a.camera_id === state.selectedCamera.id);
            if (!camHasUnackAlert) {
                state.selectedCamera.status = 'ONLINE';
                selectCamera(state.selectedCamera.id);
                updateHighwayMapMarkers();
            }
        }
        if (!container.querySelector('#no-accident-card') && container.children.length === 0) {
            container.innerHTML = '';
        }
        return;
    }

    // If there is a pending AI result, render or keep existing pending card
    if (state.pendingAiResult) {
        if (!document.getElementById('pending-ai-result-card')) {
            const result = state.pendingAiResult;
            const alertId = result.alert_id || 'ALT-PENDING';
            const sevColor = result.severity === 'HIGH' ? 'text-rose-500 bg-rose-500/10 border-rose-500/40' : (result.severity === 'LOW' ? 'text-blue-400 bg-blue-500/10 border-blue-500/40' : 'text-amber-400 bg-amber-500/10 border-amber-500/40');
            const hospitalData = result.hospital;
            let hospitalText = (hospitalData && hospitalData.name) ? `${hospitalData.name} (${hospitalData.distance_km} km — ${hospitalData.source})` : "Nearest hospital location unavailable";

            const div = document.createElement('div');
            div.id = 'pending-ai-result-card';
            div.className = 'bg-amber-950/30 border-2 border-amber-500/70 rounded-2xl p-5 shadow-2xl space-y-4 mb-4';
            div.innerHTML = `
                <div class="flex items-center justify-between border-b border-amber-500/40 pb-3">
                    <div class="flex items-center space-x-3">
                        <div class="w-10 h-10 rounded-xl bg-amber-500/20 flex items-center justify-center text-amber-400 border border-amber-500/40 shadow-lg shadow-amber-500/20">
                            <i data-lucide="alert-triangle" class="w-6 h-6"></i>
                        </div>
                        <div>
                            <h4 class="text-lg font-black tracking-tight text-amber-400 flex items-center gap-2">
                                ⚠️ ACCIDENT DETECTED
                            </h4>
                            <p class="text-xs text-slate-300">AI VERIFIED – POLICE VERIFICATION PENDING</p>
                        </div>
                    </div>
                    <span class="px-3 py-1 rounded-full text-xs font-black uppercase border ${sevColor}">
                        SEVERITY: ${result.severity}
                    </span>
                </div>

                <div class="grid grid-cols-2 gap-3 text-xs bg-slate-900/90 p-3 rounded-xl border border-slate-800">
                    <div><span class="text-slate-400 font-medium">Incident ID:</span> <span class="font-bold text-slate-100 font-mono">${alertId}</span></div>
                    <div><span class="text-slate-400 font-medium">Camera ID:</span> <span class="font-bold text-slate-100">${result.camera_id}</span></div>
                    <div><span class="text-slate-400 font-medium">Accident Type:</span> <span class="font-bold text-amber-400 font-mono">${result.accident_type}</span></div>
                    <div><span class="text-slate-400 font-medium">Confidence:</span> <span class="font-bold text-emerald-400">${(result.average_confidence * 100).toFixed(1)}%</span></div>
                    <div class="col-span-2"><span class="text-slate-400 font-medium">Location:</span> <span class="font-medium text-slate-200 truncate">${result.location}</span></div>
                    <div class="col-span-2"><span class="text-slate-400 font-medium">Nearest Hospital:</span> <span class="font-bold text-slate-300">${hospitalText}</span></div>
                    <div class="col-span-2"><span class="text-slate-400 font-medium">Verification Status:</span> <span class="font-bold text-amber-400">PENDING POLICE VERIFICATION</span></div>
                </div>

                ${renderInsufficientEvidenceSummary(result)}
                ${renderAnalysisWarnings(result)}

                <div class="space-y-1.5" id="accident-video-section">
                    <span class="text-xs text-slate-300 font-bold uppercase tracking-wider block">${result.use_ceatc ? 'Annotated Accident Video Evidence (CEATC)' : 'Accident Video Evidence'}:</span>
                    ${result.use_ceatc && result.annotated_video
                        ? `<div class="rounded-xl overflow-hidden border border-amber-500/40 bg-black aspect-video shadow-2xl">
                               <video src="${result.annotated_video}" controls autoplay muted class="w-full h-full object-contain"></video>
                           </div>`
                        : `<div class="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs font-semibold text-amber-300">
                               ANNOTATED VIDEO UNAVAILABLE — no annotated CEATC evidence file is associated with this incident.
                           </div>`}
                </div>

                <div class="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2">
                    <button onclick="openWatchVideoModal('${result.annotated_video || result.output_video}', '${alertId}', 'ANNOTATED VIDEO EVIDENCE (CEATC)')" ${result.use_ceatc && result.annotated_video ? '' : 'disabled'} class="py-2 px-2 rounded-lg bg-blue-700 hover:bg-blue-600 text-xs font-bold text-white border border-blue-500 ${result.use_ceatc && result.annotated_video ? '' : 'opacity-50 cursor-not-allowed'}">
                        <i data-lucide="play-circle" class="w-3.5 h-3.5"></i> ANNOTATED
                    </button>
                    <button onclick="openWatchVideoModal('${result.original_video || result.output_video}', '${alertId}', 'ORIGINAL CCTV VIDEO FOOTAGE')" class="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center justify-center gap-1">
                        <i data-lucide="film" class="w-3.5 h-3.5"></i> ORIGINAL
                    </button>
                    <button onclick="focusCameraMap('${result.camera_id}')" class="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center justify-center gap-1">
                        <i data-lucide="map-pin" class="w-3.5 h-3.5"></i> MAP
                    </button>
                    ${(result.accident_verified === true && result.analysis_status !== 'failed' && alertId !== 'ALT-PENDING')
                        ? `<button onclick="viewXaiReport('${escapeHtml(alertId)}', getFirstIncidentIdForAlert('${escapeHtml(alertId)}'))" class="py-2 px-2 rounded-lg bg-slate-700 hover:bg-slate-600 text-xs font-bold text-slate-100 border border-slate-500 flex items-center justify-center gap-1">
                               <i data-lucide="file-search" class="w-3.5 h-3.5"></i> VIEW XAI REPORT
                           </button>`
                        : ''}
                    <button id="btn-notify-police-action" onclick="notifyPoliceControlRoom('${alertId}')" class="py-2 px-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-xs font-bold text-white shadow-lg shadow-amber-600/30 flex items-center justify-center gap-1">
                        <i data-lucide="send" class="w-3.5 h-3.5"></i> NOTIFY POLICE
                    </button>
                </div>
            `;
            container.prepend(div);
            lucide.createIcons();
            const vid = div.querySelector('video');
            if (vid) {
                logVideoState(vid, "Highway Pending Card Created");
                vid.addEventListener('play', () => logVideoState(vid, "Highway Pending Card Play"));
            }
        }
    }

    // Render active incident cards bound to alert_id
    incidentKeys.forEach(alertId => {
        const cardId = `ai-result-card-${alertId}`;
        const incidentAlert = state.alerts.find(a => a.id === alertId || a.alert_id === alertId);
        const currentStatus = incidentAlert ? incidentAlert.incident_status : 'AI_VERIFIED';

        let headerTitle = "⚠️ ACCIDENT DETECTED";
        let subTitle = "AI VERIFIED – POLICE VERIFICATION PENDING";
        let headerColor = "text-amber-400";
        let cardBorder = "border-amber-500/70 bg-amber-950/30";

        if (currentStatus === 'SENT_TO_POLICE') {
            headerTitle = "⚠️ ACCIDENT DETECTED";
            subTitle = "POLICE VERIFICATION PENDING (SENT TO POLICE)";
            headerColor = "text-amber-400";
            cardBorder = "border-amber-500/70 bg-amber-950/30";
        } else if (currentStatus === 'POLICE_CONFIRMED' || currentStatus === 'HOSPITAL_NOTIFIED') {
            headerTitle = "🔴 ACCIDENT CONFIRMED BY POLICE";
            subTitle = "HOSPITAL NOTIFIED";
            headerColor = "text-emerald-400";
            cardBorder = "border-emerald-500/70 bg-emerald-950/30";
        } else if (currentStatus === 'POLICE_REJECTED') {
            headerTitle = "✖ INCIDENT REJECTED";
            subTitle = "POLICE REJECTED / FALSE DETECTION";
            headerColor = "text-slate-400";
            cardBorder = "border-slate-700 bg-slate-900/60";
        } else if (currentStatus === 'RESPONSE_IN_PROGRESS') {
            headerTitle = "🚑 RESPONSE IN PROGRESS";
            subTitle = "POLICE CONFIRMED – HOSPITAL ACKNOWLEDGED";
            headerColor = "text-blue-400";
            cardBorder = "border-blue-500/70 bg-blue-950/30";
        } else if (currentStatus === 'RESOLVED') {
            headerTitle = "✓ INCIDENT RESOLVED";
            subTitle = "EMERGENCY RESPONSE COMPLETED";
            headerColor = "text-emerald-400";
            cardBorder = "border-emerald-500/70 bg-emerald-950/30";
        }

        if (!document.getElementById(cardId)) {
            const result = state.activeIncidents[alertId];
            const sevColor = result.severity === 'HIGH' ? 'text-rose-500 bg-rose-500/10 border-rose-500/40' : (result.severity === 'LOW' ? 'text-blue-400 bg-blue-500/10 border-blue-500/40' : 'text-amber-400 bg-amber-500/10 border-amber-500/40');
            const hospitalData = result.hospital;
            let hospitalText = (hospitalData && hospitalData.name) ? `${hospitalData.name} (${hospitalData.distance_km} km — ${hospitalData.source})` : "Nearest hospital location unavailable";

            const div = document.createElement('div');
            div.id = cardId;
            div.setAttribute('data-alert-card', 'true');
            div.setAttribute('data-alert-id', alertId);
            div.className = `${cardBorder} border-2 rounded-2xl p-5 shadow-2xl space-y-4 mb-4`;
            div.innerHTML = `
                <div class="flex items-center justify-between border-b border-slate-700 pb-3">
                    <div class="flex items-center space-x-3">
                        <div class="w-10 h-10 rounded-xl bg-slate-800 flex items-center justify-center ${headerColor} border border-slate-700 shadow-lg">
                            <i data-lucide="alert-triangle" class="w-6 h-6"></i>
                        </div>
                        <div>
                            <h4 class="text-lg font-black tracking-tight ${headerColor} flex items-center gap-2">
                                ${headerTitle}
                            </h4>
                            <p class="text-xs text-slate-300">${subTitle}</p>
                        </div>
                    </div>
                    <span class="px-3 py-1 rounded-full text-xs font-black uppercase border ${sevColor}">
                        SEVERITY: ${result.severity}
                    </span>
                </div>

                <div class="grid grid-cols-2 gap-3 text-xs bg-slate-900/90 p-3 rounded-xl border border-slate-800">
                    <div><span class="text-slate-400 font-medium">Incident ID:</span> <span class="font-bold text-rose-400 font-mono">${alertId}</span></div>
                    <div><span class="text-slate-400 font-medium">Camera ID:</span> <span class="font-bold text-slate-100">${result.camera_id}</span></div>
                    <div><span class="text-slate-400 font-medium">Accident Type:</span> <span class="font-bold text-amber-400 font-mono">${result.accident_type}</span></div>
                    <div><span class="text-slate-400 font-medium">Confidence:</span> <span class="font-bold text-emerald-400">${(result.average_confidence * 100).toFixed(1)}%</span></div>
                    <div class="col-span-2"><span class="text-slate-400 font-medium">Location:</span> <span class="font-medium text-slate-200 truncate">${result.location}</span></div>
                    <div class="col-span-2"><span class="text-slate-400 font-medium">Nearest Hospital:</span> <span class="font-bold text-slate-300">${hospitalText}</span></div>
                </div>

                ${renderInsufficientEvidenceSummary(result)}
                ${renderAnalysisWarnings(result)}

                <div class="space-y-1.5" id="accident-video-section-${alertId}">
                    <span class="text-xs text-slate-300 font-bold uppercase tracking-wider block">${result.use_ceatc ? 'Annotated Accident Video Evidence (CEATC)' : 'Accident Video Evidence'}:</span>
                    ${result.use_ceatc && result.annotated_video
                        ? `<div class="rounded-xl overflow-hidden border border-slate-700 bg-black aspect-video shadow-2xl">
                               <video src="${result.annotated_video}" controls autoplay muted class="w-full h-full object-contain"></video>
                           </div>`
                        : `<div class="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs font-semibold text-amber-300">
                               ANNOTATED VIDEO UNAVAILABLE — no annotated CEATC evidence file is associated with this incident.
                           </div>`}
                </div>

                <div class="grid grid-cols-4 gap-2 pt-2">
                    <button onclick="openWatchVideoModal('${result.annotated_video || result.output_video}', '${alertId}', 'ANNOTATED VIDEO EVIDENCE (CEATC)')" ${result.use_ceatc && result.annotated_video ? '' : 'disabled'} class="py-2 px-2 rounded-lg bg-blue-700 hover:bg-blue-600 text-xs font-bold text-white border border-blue-500 ${result.use_ceatc && result.annotated_video ? '' : 'opacity-50 cursor-not-allowed'}">
                        <i data-lucide="play-circle" class="w-3.5 h-3.5"></i> ANNOTATED
                    </button>
                    <button onclick="openWatchVideoModal('${result.original_video || result.output_video}', '${alertId}', 'ORIGINAL CCTV VIDEO FOOTAGE')" class="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center justify-center gap-1">
                        <i data-lucide="film" class="w-3.5 h-3.5"></i> ORIGINAL
                    </button>
                    <button onclick="focusCameraMap('${result.camera_id}')" class="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center justify-center gap-1">
                        <i data-lucide="map-pin" class="w-3.5 h-3.5"></i> MAP
                    </button>
                    ${(result.accident_verified === true && result.analysis_status !== 'failed' && alertId !== 'ALT-PENDING')
                        ? `<button onclick="viewXaiReport('${escapeHtml(alertId)}', getFirstIncidentIdForAlert('${escapeHtml(alertId)}'))" class="py-2 px-2 rounded-lg bg-slate-700 hover:bg-slate-600 text-xs font-bold text-slate-100 border border-slate-500 flex items-center justify-center gap-1">
                               <i data-lucide="file-search" class="w-3.5 h-3.5"></i> VIEW XAI REPORT
                           </button>`
                        : ''}
                </div>
            `;
            container.appendChild(div);
            lucide.createIcons();
            const vid = div.querySelector('video');
            if (vid) {
                logVideoState(vid, `Highway Incident Card Created (${alertId})`);
                vid.addEventListener('play', () => logVideoState(vid, `Highway Incident Card Play (${alertId})`));
            }
        }
    });
}

function scrollToVideo(alertId) {
    const targetId = alertId ? `accident-video-section-${alertId}` : 'accident-video-section';
    const el = document.getElementById(targetId);
    if (el) el.scrollIntoView({ behavior: 'smooth' });
}

function focusCameraMap(cameraId) {
    selectCamera(cameraId);
    const mapEl = document.getElementById('highway-map');
    if (mapEl) mapEl.scrollIntoView({ behavior: 'smooth' });
}

// Open a full-screen modal to watch incident footage.
// `videoLabel` makes the evidence source explicit: annotated CEATC footage is
// never presented under the same label as the original camera footage.
function openWatchVideoModal(videoUrl, incidentId, videoLabel = 'INCIDENT VIDEO FOOTAGE') {
    // Remove any existing instance
    const existing = document.getElementById('watch-video-modal');
    if (existing) existing.remove();

    const modal = document.createElement('div');
    modal.id = 'watch-video-modal';
    modal.className = 'fixed inset-0 bg-black/90 z-50 flex items-center justify-center p-4';
    modal.innerHTML = `
        <div class="bg-[#111827] border border-slate-700 rounded-2xl max-w-4xl w-full shadow-2xl flex flex-col overflow-hidden">
            <div class="flex items-center justify-between px-5 py-3 border-b border-slate-800">
                <div class="flex items-center gap-3">
                    <div class="w-8 h-8 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center text-blue-400">
                        <i data-lucide="video" class="w-4 h-4"></i>
                    </div>
                    <div>
                        <h3 class="text-sm font-bold text-slate-100">${videoLabel}</h3>
                        <p class="text-xs text-slate-400">Incident ID: ${incidentId || '—'}</p>
                    </div>
                </div>
                <button onclick="document.getElementById('watch-video-modal').remove()"
                    class="p-2 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors">
                    <i data-lucide="x" class="w-5 h-5"></i>
                </button>
            </div>
            <div class="bg-black aspect-video flex items-center justify-center">
                <video src="${videoUrl}" controls autoplay class="w-full h-full object-contain"></video>
            </div>
            <div class="px-5 py-3 border-t border-slate-800 flex justify-end">
                <button onclick="document.getElementById('watch-video-modal').remove()"
                    class="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center gap-2">
                    <i data-lucide="x" class="w-4 h-4"></i> Close
                </button>
            </div>
        </div>
    `;

    // Close on backdrop click
    modal.addEventListener('click', (e) => {
        if (e.target === modal) modal.remove();
    });

    document.body.appendChild(modal);
    lucide.createIcons();
}

// View XAI Report for CEATC incidents
async function viewXaiReport(alertId, incidentId = null) {
    try {
        // Build URL with optional incident_id query parameter
        let url = `/api/xai-report/${encodeURIComponent(alertId)}`;
        if (incidentId) {
            url += `?incident_id=${encodeURIComponent(incidentId)}`;
        }

        const res = await fetch(url);
        const data = await res.json();

        if (data.status === 'success') {
            // Create modal to display XAI report
            const modal = document.createElement('div');
            modal.className = 'fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4';
            
            // Build incident selector if multiple incidents available
            let incidentSelector = '';
            if (data.available_incidents && data.available_incidents.length > 1) {
                const options = data.available_incidents.map(id => 
                    `<option value="${id}" ${id === data.incident_id ? 'selected' : ''}>${id}</option>`
                ).join('');
                incidentSelector = `
                    <div class="mb-4 flex items-center gap-3">
                        <label class="text-xs font-semibold text-slate-300">Select Incident:</label>
                        <select id="xai-incident-selector" class="bg-slate-900 border border-slate-700 text-slate-200 text-xs rounded-lg px-3 py-2 focus:outline-none focus:border-blue-500">
                            ${options}
                        </select>
                    </div>
                `;
            }

            modal.innerHTML = `
                <div class="bg-[#111827] border border-slate-800 rounded-2xl max-w-4xl w-full max-h-[90vh] overflow-hidden shadow-2xl flex flex-col">
                    <div class="flex items-center justify-between p-4 border-b border-slate-800">
                        <div class="flex items-center gap-3">
                            <div class="w-10 h-10 rounded-xl bg-blue-600/20 flex items-center justify-center text-blue-400 border border-blue-500/40">
                                <i data-lucide="file-text" class="w-5 h-5"></i>
                            </div>
                            <div>
                                <h3 class="text-lg font-bold text-slate-100">XAI Incident Report</h3>
                                <p class="text-xs text-slate-400">Alert ID: ${escapeHtml(alertId)} | Incident ID: ${escapeHtml(data.incident_id)}</p>
                            </div>
                        </div>
                        <button onclick="this.closest('.fixed').remove()" class="p-2 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors">
                            <i data-lucide="x" class="w-5 h-5"></i>
                        </button>
                    </div>
                    <div class="p-4 border-b border-slate-800">
                        ${incidentSelector}
                    </div>
                    <div class="flex-1 overflow-auto p-6">
                        <pre class="text-xs text-slate-300 whitespace-pre-wrap font-mono leading-relaxed">${escapeHtml(data.markdown_report)}</pre>
                    </div>
                    <div class="p-4 border-t border-slate-800 flex justify-end">
                        <button onclick="this.closest('.fixed').remove()" class="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-slate-200 border border-slate-700 flex items-center gap-2">
                            <i data-lucide="x" class="w-4 h-4"></i> Close Report
                        </button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
            
            // Add event listener for incident selector if present
            const selector = modal.querySelector('#xai-incident-selector');
            if (selector) {
                selector.addEventListener('change', (e) => {
                    const newIncidentId = e.target.value;
                    modal.remove();
                    viewXaiReport(alertId, newIncidentId);
                });
            }
            
            lucide.createIcons();
        } else {
            alert('Failed to load XAI report: ' + (data.detail || 'Unknown error'));
        }
    } catch (err) {
        console.error('Error loading XAI report:', err);
        alert('Unable to load XAI report. Please try again.');
    }
}

// Notify Police Control Room - Send incident from Highway to Police
async function notifyPoliceControlRoom(alertId) {
    const targetId = alertId || (state.pendingAiResult ? state.pendingAiResult.alert_id : null);
    if (!targetId && !state.pendingAiResult) {
        alert('No incident result available to notify police.');
        return;
    }

    const btnNotify = document.getElementById('btn-notify-police-action');
    if (btnNotify) {
        btnNotify.disabled = true;
        btnNotify.className = "py-2 px-2 rounded-lg bg-slate-800 text-slate-500 text-xs font-bold border border-slate-700 flex items-center justify-center gap-1 cursor-not-allowed";
        btnNotify.innerHTML = `<i data-lucide="clock" class="w-3.5 h-3.5"></i> SENT TO POLICE`;
    }

    try {
        const res = await fetch(`/api/alerts/${targetId}/notify-police`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        const data = await res.json();
        if (data.status === 'success' || data.success === true) {
            if (state.pendingAiResult) {
                const resObj = state.pendingAiResult;
                const aId = data.alert.id || data.alert.alert_id || targetId;
                resObj.alert_id = aId;
                state.activeIncidents[aId] = resObj;
                state.pendingAiResult = null;
            }

            await fetchAlerts();
            renderActiveIncidentCards();
            renderHighwayAlertsList();

            alert(`✓ Incident sent to Police Control Room\n\nIncident ID: ${targetId}\nPolice Verification: PENDING`);
        }
    } catch (err) {
        console.error('Error notifying police:', err);
        alert("Unable to notify police. Please retry.");
        if (btnNotify) {
            btnNotify.disabled = false;
            btnNotify.className = "py-2 px-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-xs font-bold text-white shadow-lg shadow-amber-600/30 flex items-center justify-center gap-1";
            btnNotify.innerHTML = `<i data-lucide="send" class="w-3.5 h-3.5"></i> NOTIFY POLICE`;
        }
    }
}

// Fetch Alerts from Server
async function fetchAlerts() {
    try {
        const res = await fetch('/api/alerts');
        const data = await res.json();
        if (data.status === 'success' || data.success === true) {
            state.alerts = data.alerts;
            updateAlertTelemetryStats();
            renderHighwayAlertsList();
            renderActiveIncidentCards(); // Purge acknowledged accident result cards automatically
            if (state.activeView === 'police') {
                renderPoliceAlertsList();
            }
        }
    } catch (err) {
        console.error('Error fetching alerts:', err);
    }
}

// Render Highway Authority Active Alerts Telemetry List
// Requirements: Show alerts sent to police, display their verification status
function renderHighwayAlertsList() {
    const container = document.getElementById('highway-alerts-list');
    const badgeCount = document.getElementById('stat-alerts-count');
    const highwayBadge = document.getElementById('highway-alerts-count-badge');
    if (!container) return;

    // Show all alerts that have been sent to police
    const sentToPoliceAlerts = state.alerts.filter(alt => alt.incident_status !== 'AI_DETECTED');

    if (badgeCount) badgeCount.innerText = sentToPoliceAlerts.length;
    if (highwayBadge) highwayBadge.innerText = `${sentToPoliceAlerts.length} Alert${sentToPoliceAlerts.length !== 1 ? 's' : ''}`;

    if (sentToPoliceAlerts.length === 0) {
        container.innerHTML = `
            <div class="text-xs text-slate-500 p-3 bg-slate-900/40 rounded-xl text-center border border-slate-800">
                NO INCIDENTS SENT TO POLICE
            </div>
        `;
        return;
    }

    container.innerHTML = sentToPoliceAlerts.map(alt => {
        const hName = alt.hospital && alt.hospital.name ? alt.hospital.name : 'Nearest Hospital';

        let statusBadge = '';
        if (alt.incident_status === 'SENT_TO_POLICE') {
            statusBadge = `
                <div class="p-2 rounded-lg bg-amber-950/40 border border-amber-500/40 text-amber-400 font-bold text-xs flex items-center justify-between">
                    <span class="flex items-center gap-1.5"><i data-lucide="clock" class="w-4 h-4 text-amber-400"></i> SENT TO POLICE</span>
                    <span class="text-[10px] font-mono text-slate-400">Sent: ${alt.timestamp}</span>
                </div>
            `;
        } else if (alt.incident_status === 'POLICE_CONFIRMED') {
            statusBadge = `
                <div class="p-2 rounded-lg bg-emerald-950/40 border border-emerald-500/40 text-emerald-400 font-bold text-xs flex items-center justify-between">
                    <span class="flex items-center gap-1.5"><i data-lucide="check-circle-2" class="w-4 h-4 text-emerald-400"></i> POLICE CONFIRMED</span>
                    <span class="text-[10px] font-mono text-slate-400">${alt.police_acknowledged_at || ''}</span>
                </div>
            `;
        } else if (alt.incident_status === 'POLICE_REJECTED') {
            statusBadge = `
                <div class="p-2 rounded-lg bg-slate-950/40 border border-slate-600/40 text-slate-400 font-bold text-xs flex items-center justify-between">
                    <span class="flex items-center gap-1.5"><i data-lucide="x-circle" class="w-4 h-4 text-slate-400"></i> POLICE REJECTED</span>
                    <span class="text-[10px] font-mono text-slate-400">${alt.police_rejected_at || ''}</span>
                </div>
            `;
        } else {
            statusBadge = `
                <div class="p-2 rounded-lg bg-blue-950/40 border border-blue-500/40 text-blue-400 font-bold text-xs flex items-center justify-between">
                    <span class="flex items-center gap-1.5"><i data-lucide="activity" class="w-4 h-4 text-blue-400"></i> ${alt.incident_status}</span>
                    <span class="text-[10px] font-mono text-slate-400">${alt.timestamp}</span>
                </div>
            `;
        }

        return `
            <div class="p-3 rounded-xl border border-slate-800 bg-slate-900/60 space-y-2">
                <div class="flex items-center justify-between text-xs">
                    <span class="font-bold text-slate-200">Alert ID: ${alt.id} (${alt.camera_id})</span>
                    <span class="text-rose-400 font-mono font-bold">${alt.accident_type}</span>
                </div>
                <div class="text-xs text-slate-400 flex items-center justify-between">
                    <span>Location: ${alt.location}</span>
                    <span class="text-slate-300">Hospital: <strong class="text-rose-400">${hName}</strong></span>
                </div>
                ${statusBadge}
            </div>
        `;
    }).join('');

    lucide.createIcons();
}

// Update Global Telemetry Counters
function updateCameraTelemetryStats() {
    document.getElementById('stat-cameras-count').innerText = state.cameras.length;
    const active = state.cameras.filter(c => c.status === 'ONLINE' || c.status === 'ACCIDENT').length;
    document.getElementById('stat-active-count').innerText = active;
}

function updateAlertTelemetryStats() {
    const sentToPoliceCount = state.alerts.filter(a => a.incident_status !== 'AI_DETECTED').length;
    document.getElementById('stat-alerts-count').innerText = sentToPoliceCount;
    document.getElementById('stat-incidents-count').innerText = state.alerts.length;

    const hospitalBadge = document.getElementById('hospital-badge-count');
    if (hospitalBadge) {
        const policeConfirmedCount = state.alerts.filter(a => a.incident_status === 'POLICE_CONFIRMED' && !a.acknowledged).length;
        if (policeConfirmedCount > 0) {
            hospitalBadge.innerText = policeConfirmedCount;
            hospitalBadge.classList.remove('hidden');
        } else {
            hospitalBadge.classList.add('hidden');
        }
    }

    const policeBadge = document.getElementById('police-badge-count');
    if (policeBadge) {
        const pendingPoliceCount = state.alerts.filter(a => a.incident_status === 'SENT_TO_POLICE').length;
        if (pendingPoliceCount > 0) {
            policeBadge.innerText = pendingPoliceCount;
            policeBadge.classList.remove('hidden');
        } else {
            policeBadge.classList.add('hidden');
        }
    }
}

// Render Police Control Room Incoming Incidents List
function renderPoliceAlertsList() {
    const container = document.getElementById('police-alerts-list');
    const feedCount = document.getElementById('police-alert-feed-count');
    if (!container) return;

    // Show incidents awaiting verification and incidents already confirmed by
    // police; confirmed entries remain selectable so their reports can be
    // generated and downloaded after confirmation.
    const policeIncidents = state.alerts.filter(alt =>
        alt.incident_status === 'SENT_TO_POLICE' || alt.incident_status === 'POLICE_CONFIRMED');
    const pendingIncidents = policeIncidents;

    if (feedCount) feedCount.innerText = `${pendingIncidents.length} Incident${pendingIncidents.length !== 1 ? 's' : ''}`;

    if (pendingIncidents.length === 0) {
        container.innerHTML = `
            <div class="text-xs text-slate-500 p-3 bg-slate-900/40 rounded-xl text-center border border-slate-800">
                NO PENDING INCIDENTS
            </div>
        `;
        return;
    }

    container.innerHTML = pendingIncidents.map(alt => {
        const sevColor = alt.severity === 'HIGH' ? 'text-rose-400' : (alt.severity === 'LOW' ? 'text-blue-400' : 'text-amber-400');
        const isSelected = state.selectedPoliceIncident && (state.selectedPoliceIncident.id === alt.id || state.selectedPoliceIncident.alert_id === alt.id);

        return `
            <div onclick="selectPoliceIncident('${alt.id}')" class="p-3 rounded-xl border ${isSelected ? 'border-amber-500 bg-amber-950/30' : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'} cursor-pointer transition-all space-y-2">
                <div class="flex items-center justify-between text-xs">
                    <span class="font-bold text-slate-200">${alt.id}</span>
                    <span class="${sevColor} font-mono font-bold">${alt.severity}</span>
                </div>
                <div class="text-xs text-slate-400 flex items-center justify-between">
                    <span>${alt.camera_id}</span>
                    <span class="text-slate-300">${alt.accident_type}</span>
                </div>
                <div class="text-[10px] text-amber-400 font-semibold flex items-center justify-between">
                    <span>Status: ${alt.incident_status === 'POLICE_CONFIRMED' ? 'CONFIRMED — REPORT READY' : 'PENDING VERIFICATION'}</span>
                    <span>${alt.timestamp}</span>
                </div>
            </div>
        `;
    }).join('');

    lucide.createIcons();
}

// Select Police Incident for Review
function selectPoliceIncident(alertId) {
    const incident = state.alerts.find(a => a.id === alertId || a.alert_id === alertId);
    if (!incident) return;

    state.selectedPoliceIncident = incident;
    renderPoliceAlertsList();
    renderPoliceIncidentDetail(incident);
}

// Render Police Incident Detail Card
function renderPoliceIncidentDetail(incident) {
    const detailCard = document.getElementById('police-incident-detail-card');
    const emptyState = document.getElementById('police-empty-state');

    if (!incident) {
        detailCard.classList.add('hidden');
        emptyState.classList.remove('hidden');
        return;
    }

    detailCard.classList.remove('hidden');
    emptyState.classList.add('hidden');

    // Update incident details
    document.getElementById('police-incident-id').innerText = `INCIDENT #${incident.id}`;
    document.getElementById('police-incident-status').innerText =
        incident.incident_status === 'POLICE_CONFIRMED'
            ? 'Status: CONFIRMED BY POLICE'
            : 'Status: Pending Verification';
    document.getElementById('police-incident-severity').innerText = `SEVERITY: ${incident.severity}`;
    document.getElementById('police-incident-camera').innerText = incident.camera_id;
    document.getElementById('police-incident-location').innerText = incident.location;
    document.getElementById('police-incident-type').innerText = incident.accident_type;
    document.getElementById('police-incident-confidence').innerText = `${(incident.confidence * 100).toFixed(1)}%`;
    document.getElementById('police-incident-time').innerText = incident.timestamp;

    // Set the embedded player to the annotated CEATC video only. The original
    // video remains available through its dedicated ORIGINAL VIDEO button and
    // is never silently substituted for annotated evidence.
    const videoEl = document.getElementById('police-incident-video');
    const videoLabelEl = document.getElementById('police-incident-video-label');
    const videoUnavailableEl = document.getElementById('police-incident-video-unavailable');
    if (videoEl) {
        videoEl.src = incident.annotated_video_url || '';
        videoEl.classList.toggle('hidden', !incident.annotated_video_url);
    }
    if (videoLabelEl) {
        videoLabelEl.innerHTML = '<i data-lucide="video" class="w-3.5 h-3.5 text-blue-400"></i> ANNOTATED ACCIDENT FOOTAGE (CEATC)';
    }
    if (videoUnavailableEl) {
        videoUnavailableEl.classList.toggle('hidden', Boolean(incident.annotated_video_url));
    }

    // Inject Watch Video / Original Video / Generate Report buttons into the
    // verification-actions row on first render, then update their state each
    // time an incident is selected.
    const rejectBtn = document.getElementById('btn-police-reject');
    if (rejectBtn) {
        // Inject Watch Video button (annotated CEATC output) if not yet present
        if (!document.getElementById('btn-police-watch-video')) {
            const watchBtn = document.createElement('button');
            watchBtn.id = 'btn-police-watch-video';
            watchBtn.className = 'hidden px-5 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center gap-2 bg-blue-700 hover:bg-blue-600 text-white border border-blue-500 shadow-lg shadow-blue-700/30';
            watchBtn.innerHTML = '<i data-lucide="play-circle" class="w-4 h-4"></i> WATCH ANNOTATED VIDEO';
            rejectBtn.parentElement.insertBefore(watchBtn, rejectBtn);
        }
        // Inject Original Video button alongside the annotated video
        if (!document.getElementById('btn-police-watch-original')) {
            const originalBtn = document.createElement('button');
            originalBtn.id = 'btn-police-watch-original';
            originalBtn.className = 'hidden px-5 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center gap-2 bg-slate-700 hover:bg-slate-600 text-white border border-slate-500 shadow-lg shadow-slate-700/30';
            originalBtn.innerHTML = '<i data-lucide="film" class="w-4 h-4"></i> ORIGINAL VIDEO';
            rejectBtn.parentElement.insertBefore(originalBtn, rejectBtn);
        }
        // Inject View XAI Report button if not yet present
        if (!document.getElementById('btn-police-view-xai')) {
            const xaiBtn = document.createElement('button');
            xaiBtn.id = 'btn-police-view-xai';
            xaiBtn.className = 'hidden px-5 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center gap-2 bg-slate-700 hover:bg-slate-600 text-slate-100 border border-slate-500 shadow-lg shadow-slate-700/30';
            xaiBtn.innerHTML = '<i data-lucide="file-search" class="w-4 h-4"></i> VIEW XAI REPORT';
            rejectBtn.parentElement.insertBefore(xaiBtn, rejectBtn);
        }
        // Inject the single post-confirmation GENERATE REPORT button.
        if (!document.getElementById('btn-police-generate-report')) {
            const reportBtn = document.createElement('button');
            reportBtn.id = 'btn-police-generate-report';
            reportBtn.className = 'hidden px-5 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center gap-2 bg-indigo-700 hover:bg-indigo-600 text-white border border-indigo-500 shadow-lg shadow-indigo-700/30';
            reportBtn.innerHTML = '<i data-lucide="file-down" class="w-4 h-4"></i> GENERATE REPORT';
            rejectBtn.parentElement.insertBefore(reportBtn, rejectBtn);
        }
        // Inject a selector for the exact CEATC incident when an alert carries
        // multiple incidents. One click then generates exactly one PDF.
        if (!document.getElementById('police-report-incident-selector')) {
            const selector = document.createElement('select');
            selector.id = 'police-report-incident-selector';
            selector.className = 'hidden bg-slate-900 border border-indigo-500/50 text-indigo-200 text-xs rounded-xl px-3 py-2.5 focus:outline-none focus:border-indigo-400';
            rejectBtn.parentElement.insertBefore(selector, rejectBtn);
        }
    }

    // Wire up Watch Video button. It plays the exact annotated CEATC MP4 and
    // stays hidden when no annotated file is associated with the incident;
    // the original video has its own separate button.
    const watchVideoBtn = document.getElementById('btn-police-watch-video');
    if (watchVideoBtn) {
        if (incident.annotated_video_url) {
            watchVideoBtn.classList.remove('hidden');
            watchVideoBtn.onclick = () => openWatchVideoModal(
                incident.annotated_video_url, incident.id,
                'ANNOTATED VIDEO EVIDENCE (CEATC)');
        } else {
            watchVideoBtn.classList.add('hidden');
        }
    }

    // Wire up Original Video button (kept separate from the annotated video)
    const watchOriginalBtn = document.getElementById('btn-police-watch-original');
    if (watchOriginalBtn) {
        if (incident.original_video_url || incident.video_url) {
            watchOriginalBtn.classList.remove('hidden');
            watchOriginalBtn.onclick = () => openWatchVideoModal(
                incident.original_video_url || incident.video_url, incident.id,
                'ORIGINAL CCTV VIDEO FOOTAGE');
        } else {
            watchOriginalBtn.classList.add('hidden');
        }
    }

    // Hide verification actions after police confirmation. The confirmed status
    // text above replaces the CONFIRM INCIDENT button, repeated confirmation is
    // prevented, and GENERATE REPORT remains available.
    const confirmedByPolice = incident.incident_status === 'POLICE_CONFIRMED';
    const confirmActionBtn = document.getElementById('btn-police-confirm');
    if (confirmActionBtn) {
        confirmActionBtn.classList.toggle('hidden', confirmedByPolice);
        confirmActionBtn.disabled = confirmedByPolice;
    }
    if (rejectBtn) {
        rejectBtn.classList.toggle('hidden', confirmedByPolice);
        rejectBtn.disabled = confirmedByPolice;
    }

    // Populate the incident-specific report selector. The GENERATE REPORT button
    // always targets exactly the selected CEATC incident; it never loops over
    // every incident attached to the alert.
    const reportSelector = document.getElementById('police-report-incident-selector');
    const incidentIds = Array.isArray(incident.incident_ids) ? incident.incident_ids : [];
    if (reportSelector) {
        if (incident.incident_status === 'POLICE_CONFIRMED' && incidentIds.length > 1) {
            reportSelector.classList.remove('hidden');
            reportSelector.innerHTML = incidentIds.map(id =>
                `<option value="${id}">${id}</option>`).join('');
            const preferredId = state.selectedPoliceIncidentReportId &&
                incidentIds.includes(state.selectedPoliceIncidentReportId)
                ? state.selectedPoliceIncidentReportId
                : incidentIds[0];
            reportSelector.value = preferredId;
            state.selectedPoliceIncidentReportId = preferredId;
            reportSelector.onchange = () => {
                state.selectedPoliceIncidentReportId = reportSelector.value;
            };
        } else {
            reportSelector.classList.add('hidden');
            reportSelector.onchange = null;
            state.selectedPoliceIncidentReportId = incidentIds[0] || null;
        }
    }

    // Wire the VIEW XAI REPORT button for confirmed incidents that carry valid
    // incident IDs (hidden for failed analyses or alerts without incident IDs).
    const viewXaiBtn = document.getElementById('btn-police-view-xai');
    if (viewXaiBtn) {
        const alertId = incident.id || incident.alert_id;
        const canViewXai = Boolean(alertId)
            && incident.incident_status !== 'ANALYSIS_FAILED'
            && incidentIds.length > 0;
        if (canViewXai) {
            viewXaiBtn.classList.remove('hidden');
            viewXaiBtn.onclick = () => {
                const selectedIncidentId = (state.selectedPoliceIncidentReportId &&
                    incidentIds.includes(state.selectedPoliceIncidentReportId))
                    ? state.selectedPoliceIncidentReportId
                    : incidentIds[0];
                viewXaiReport(alertId, selectedIncidentId);
            };
        } else {
            viewXaiBtn.classList.add('hidden');
            viewXaiBtn.onclick = null;
        }
    }

    // Wire the single GENERATE REPORT button. It appears only after police
    // confirmation and generates/downloads exactly one selected PDF report.
    const generateReportBtn = document.getElementById('btn-police-generate-report');
    if (generateReportBtn) {
        const hasIncidentReports = incidentIds.length > 0;
        if (incident.incident_status === 'POLICE_CONFIRMED' && hasIncidentReports) {
            generateReportBtn.classList.remove('hidden');
            // Assignment (not addEventListener) replaces any prior handler and
            // therefore cannot accumulate duplicate listeners across re-renders.
            generateReportBtn.onclick = () => generatePoliceReports(incident);
        } else {
            generateReportBtn.classList.add('hidden');
            generateReportBtn.onclick = null;
        }
    }

    // Initialize police map
    initPoliceMap(incident);

    lucide.createIcons();
}

// Initialize Police Dashboard Incident Map
function initPoliceMap(incident) {
    const mapElement = document.getElementById('police-incident-map');
    if (!mapElement) return;

    // Remove existing map if any
    if (state.policeMap) {
        state.policeMap.remove();
        state.policeMap = null;
    }

    const cam = state.cameras.find(c => c.id === incident.camera_id) || state.cameras[2];

    state.policeMap = L.map('police-incident-map', {
        center: [cam.lat, cam.lng],
        zoom: 13,
        zoomControl: true
    });

    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        maxZoom: 19
    }).addTo(state.policeMap);

    // Add accident location marker
    const accIcon = L.divIcon({
        className: 'custom-camera-marker',
        html: `<div class="marker-pin accident"></div><div style="margin-top: 36px;" class="bg-rose-600 text-[10px] font-bold text-white px-2 py-0.5 rounded border border-rose-400 shadow font-mono">🚨 ACCIDENT</div>`,
        iconSize: [30, 42],
        iconAnchor: [15, 21]
    });
    L.marker([cam.lat, cam.lng], { icon: accIcon }).addTo(state.policeMap);
}

// Generate and download exactly one permanent PDF investigation form for the
// CEATC incident currently selected in the Police Control Room. The function
// never iterates over every incident attached to the alert.
async function generatePoliceReports(incident) {
    if (state.policeReportGenerating) return;

    const alertId = incident.id || incident.alert_id;
    const incidentIds = Array.isArray(incident.incident_ids) ? incident.incident_ids : [];
    const incidentId = (state.selectedPoliceIncidentReportId &&
        incidentIds.includes(state.selectedPoliceIncidentReportId))
        ? state.selectedPoliceIncidentReportId
        : incidentIds[0];

    if (!alertId) {
        alert('Unable to generate report: missing alert ID.');
        return;
    }
    if (!incidentId) {
        alert('Unable to generate report: no CEATC incident report is selected for this alert.');
        return;
    }

    const button = document.getElementById('btn-police-generate-report');
    const originalLabel = button ? button.innerHTML : null;
    state.policeReportGenerating = true;
    if (button) {
        button.disabled = true;
        button.innerHTML = '<i data-lucide="loader" class="w-4 h-4"></i> GENERATING...';
        lucide.createIcons();
    }

    try {
        const url = `/api/xai-report/${encodeURIComponent(alertId)}/pdf?incident_id=${encodeURIComponent(incidentId)}`;
        const res = await fetch(url);

        if (!res.ok) {
            let detail = `HTTP ${res.status}`;
            try {
                const errorData = await res.json();
                if (errorData && errorData.detail) detail = errorData.detail;
            } catch (_) { /* non-JSON error body */ }
            alert(`Unable to generate PDF report for incident ${incidentId}:\n${detail}`);
            return;
        }

        const blob = await res.blob();
        if (!blob || blob.size === 0) {
            alert(`Report data for incident ${incidentId} is unavailable; no file was downloaded.`);
            return;
        }

        const disposition = res.headers.get('content-disposition') || '';
        const match = disposition.match(/filename="?([^";]+)"?/i);
        const fallbackName = `Police_Investigation_Form_${String(incidentId).replace(/[^A-Za-z0-9_.-]+/g, '_')}.pdf`;
        const downloadName = (match && match[1]) ? match[1] : fallbackName;

        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = downloadName;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    } catch (err) {
        console.error('Error generating police report PDF:', err);
        alert('Unable to generate the PDF report. Please try again.');
    } finally {
        state.policeReportGenerating = false;
        if (button) {
            button.disabled = false;
            button.innerHTML = originalLabel || '<i data-lucide="file-down" class="w-4 h-4"></i> GENERATE REPORT';
            lucide.createIcons();
        }
    }
}

// Police Confirm Incident
async function policeConfirmIncident() {
    if (!state.selectedPoliceIncident) return;

    // Prevent repeated confirmation of an already police-confirmed incident.
    if (state.selectedPoliceIncident.incident_status === 'POLICE_CONFIRMED') {
        renderPoliceIncidentDetail(state.selectedPoliceIncident);
        return;
    }

    const alertId = state.selectedPoliceIncident.id || state.selectedPoliceIncident.alert_id;
    const confirmBtn = document.getElementById('btn-police-confirm');
    if (confirmBtn) {
        confirmBtn.disabled = true;
    }

    try {
        const res = await fetch(`/api/alerts/${alertId}/police-confirm`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        const data = await res.json();
        if (res.ok && (data.status === 'success' || data.success === true)) {
            // Keep the confirmed incident selected, refresh it from the alert
            // store, and re-render its detail card so the POLICE CONFIRMED
            // status and GENERATE REPORT button persist across refreshes.
            await fetchAlerts();
            const refreshed = state.alerts.find(a =>
                a.id === alertId || a.alert_id === alertId);
            state.selectedPoliceIncident =
                refreshed || data.alert || state.selectedPoliceIncident;
            renderPoliceAlertsList();
            renderPoliceIncidentDetail(state.selectedPoliceIncident);

            alert(`✓ INCIDENT CONFIRMED BY POLICE\n\nHospital has been notified.\nIncident ID: ${alertId}\nYou can now generate the incident report.`);
        } else {
            if (confirmBtn) confirmBtn.disabled = false;
            alert("Unable to confirm incident. Please retry.");
        }
    } catch (err) {
        console.error('Error confirming incident:', err);
        if (confirmBtn) confirmBtn.disabled = false;
        alert("Unable to confirm incident. Please retry.");
    }
}

// Police Reject Incident
async function policeRejectIncident() {
    if (!state.selectedPoliceIncident) return;

    if (!confirm("Are you sure you want to reject this incident as a false detection?")) {
        return;
    }

    const alertId = state.selectedPoliceIncident.id || state.selectedPoliceIncident.alert_id;

    try {
        const res = await fetch(`/api/alerts/${alertId}/police-reject`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        const data = await res.json();
        if (res.ok && (data.status === 'success' || data.success === true)) {
            state.selectedPoliceIncident = null;
            await fetchAlerts();
            renderPoliceAlertsList();

            // Hide detail card, show empty state
            document.getElementById('police-incident-detail-card').classList.add('hidden');
            document.getElementById('police-empty-state').classList.remove('hidden');

            alert(`✓ INCIDENT REJECTED BY POLICE\n\nMarked as false detection.\nIncident ID: ${alertId}`);
        } else {
            alert("Unable to reject incident. Please retry.");
        }
    } catch (err) {
        console.error('Error rejecting incident:', err);
        alert("Unable to reject incident. Please retry.");
    }
}

// Update Alert Status in Backend (Acknowledge / Resolve)
async function updateAlertStatus(alertId, action) {
    let endpoint = `/api/alerts/${alertId}/hospital-acknowledge`;
    if (action === 'RESOLVED' || action === 'DISPATCHED') {
        endpoint = `/api/alerts/${alertId}/resolve`;
    }

    try {
        const res = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });
        const data = await res.json();
        if (res.ok && (data.status === 'success' || data.success === true)) {
            // Immediately update backend alert object in local state
            if (data.alert) {
                const idx = state.alerts.findIndex(a => (a.id === alertId || a.alert_id === alertId));
                if (idx !== -1) {
                    state.alerts[idx] = data.alert;
                }
            }
            await fetchAlerts();
            renderHighwayAlertsList();
            renderActiveIncidentCards();
        } else {
            alert("Unable to update alert status. Please retry.");
        }
    } catch (err) {
        console.error(`Error updating alert ${action}:`, err);
        alert("Unable to update alert status. Please retry.");
    }
}
