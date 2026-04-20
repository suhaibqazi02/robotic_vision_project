// ════════════════════════════════════════════════════════════════════════════════
// VisionOS — Frontend Logic: Tabs, Telemetry, Chart.js Diagnostics, Settings
// ════════════════════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {

    // ─── Tab Navigation (SPA Routing) ───────────────────────────────────────────
    const navTabs = document.querySelectorAll('.nav-tab');
    const views = document.querySelectorAll('.view-container');
    const pageTitle = document.getElementById('pageTitle');

    const titles = {
        live: 'Spatial Operations Command',
        diagnostics: 'System Diagnostics — Grafana View',
        settings: 'Runtime Configuration'
    };

    navTabs.forEach(tab => {
        tab.addEventListener('click', (e) => {
            e.preventDefault();
            const target = tab.dataset.view;

            navTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');

            views.forEach(v => v.classList.remove('active'));
            document.getElementById(`view-${target}`).classList.add('active');

            pageTitle.textContent = titles[target] || 'VisionOS';
        });
    });

    // ─── Telemetry Polling (Live View) ──────────────────────────────────────────
    const telemetryContainer = document.getElementById('telemetryData');
    let knownDetections = new Set();

    async function fetchTelemetry() {
        try {
            const res = await fetch('/api/telemetry');
            if (!res.ok) return;
            const detections = await res.json();

            if (telemetryContainer.querySelector('.loading')) {
                telemetryContainer.innerHTML = '';
            }

            detections.reverse().forEach(det => {
                const uid = `${det.timestamp}-${det.object}-${det.confidence}`;
                if (!knownDetections.has(uid)) {
                    knownDetections.add(uid);

                    const el = document.createElement('div');
                    el.className = 'log-item';
                    el.innerHTML = `
                        <div class="log-meta">
                            <span class="log-object">${det.object}</span>
                            <span class="log-time">${det.timestamp}</span>
                        </div>
                        <div class="log-conf">${det.confidence}</div>
                    `;
                    telemetryContainer.prepend(el);

                    while (telemetryContainer.children.length > 20) {
                        telemetryContainer.removeChild(telemetryContainer.lastChild);
                    }
                    if (knownDetections.size > 100) {
                        const it = knownDetections.keys();
                        knownDetections.delete(it.next().value);
                    }
                }
            });
        } catch (err) {
            console.error('Telemetry fetch error:', err);
        }
    }

    setInterval(fetchTelemetry, 1500);

    // ─── Chart.js Setup (Diagnostics View) ──────────────────────────────────────
    const chartDefaults = {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 400 },
        scales: {
            x: {
                display: false,
                grid: { display: false }
            },
            y: {
                grid: { color: 'rgba(255,255,255,0.04)' },
                ticks: { color: '#64748b', font: { size: 11 } }
            }
        },
        plugins: {
            legend: { display: false },
            tooltip: {
                backgroundColor: 'rgba(15, 23, 42, 0.9)',
                titleColor: '#f8fafc',
                bodyColor: '#94a3b8',
                borderColor: 'rgba(255,255,255,0.1)',
                borderWidth: 1,
                cornerRadius: 8,
                padding: 10
            }
        },
        elements: {
            point: { radius: 0 },
            line: { tension: 0.4, borderWidth: 2 }
        }
    };

    function makeGradient(ctx, r, g, b) {
        const grad = ctx.createLinearGradient(0, 0, 0, 220);
        grad.addColorStop(0, `rgba(${r},${g},${b},0.25)`);
        grad.addColorStop(1, `rgba(${r},${g},${b},0.01)`);
        return grad;
    }

    // CPU Chart
    const cpuCtx = document.getElementById('cpuChart').getContext('2d');
    const cpuChart = new Chart(cpuCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'CPU %',
                data: [],
                borderColor: '#f59e0b',
                backgroundColor: makeGradient(cpuCtx, 245, 158, 11),
                fill: true
            }]
        },
        options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, min: 0, max: 100 } } }
    });

    // RAM Chart
    const ramCtx = document.getElementById('ramChart').getContext('2d');
    const ramChart = new Chart(ramCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'RAM %',
                data: [],
                borderColor: '#f43f5e',
                backgroundColor: makeGradient(ramCtx, 244, 63, 94),
                fill: true
            }]
        },
        options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, min: 0, max: 100 } } }
    });

    // Inference Latency Chart
    const infCtx = document.getElementById('inferenceChart').getContext('2d');
    const inferenceChart = new Chart(infCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Inference (ms)',
                data: [],
                borderColor: '#3b82f6',
                backgroundColor: makeGradient(infCtx, 59, 130, 246),
                fill: true
            }]
        },
        options: chartDefaults
    });

    // FPS Chart
    const fpsCtx = document.getElementById('fpsChart').getContext('2d');
    const fpsChart = new Chart(fpsCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'FPS',
                data: [],
                borderColor: '#10b981',
                backgroundColor: makeGradient(fpsCtx, 16, 185, 129),
                fill: true
            }]
        },
        options: chartDefaults
    });

    // API Latency Chart
    const apiCtx = document.getElementById('apiChart').getContext('2d');
    const apiChart = new Chart(apiCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'API Latency (ms)',
                data: [],
                borderColor: '#06b6d4',
                backgroundColor: makeGradient(apiCtx, 6, 182, 212),
                fill: true
            }]
        },
        options: chartDefaults
    });

    // Class Distribution Bar Chart
    const classCtx = document.getElementById('classChart').getContext('2d');
    const classChart = new Chart(classCtx, {
        type: 'bar',
        data: {
            labels: [],
            datasets: [{
                label: 'Detections',
                data: [],
                backgroundColor: [
                    'rgba(59,130,246,0.6)', 'rgba(16,185,129,0.6)', 'rgba(245,158,11,0.6)',
                    'rgba(244,63,94,0.6)', 'rgba(6,182,212,0.6)', 'rgba(139,92,246,0.6)',
                    'rgba(236,72,153,0.6)', 'rgba(34,197,94,0.6)', 'rgba(251,146,60,0.6)',
                    'rgba(56,189,248,0.6)'
                ],
                borderColor: [
                    '#3b82f6', '#10b981', '#f59e0b',
                    '#f43f5e', '#06b6d4', '#8b5cf6',
                    '#ec4899', '#22c55e', '#fb923c',
                    '#38bdf8'
                ],
                borderWidth: 1,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 400 },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: '#94a3b8', font: { size: 11 } }
                },
                y: {
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { color: '#64748b', font: { size: 11 } },
                    beginAtZero: true
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15,23,42,0.9)',
                    titleColor: '#f8fafc',
                    bodyColor: '#94a3b8',
                    cornerRadius: 8
                }
            }
        }
    });

    // Helper: update a line chart with a history array
    function updateLineChart(chart, history) {
        chart.data.labels = history.map((_, i) => i);
        chart.data.datasets[0].data = history;
        chart.update('none'); // skip animation for smooth real-time feel
    }

    // ─── Diagnostics Polling ────────────────────────────────────────────────────
    async function fetchDiagnostics() {
        try {
            const res = await fetch('/api/diagnostics');
            if (!res.ok) return;
            const d = await res.json();

            // TTL Badge (visible on all pages in the header)
            document.getElementById('ttlBadge').textContent = `TTL: ${d.ttl}`;

            // KPI Cards
            document.getElementById('kpiFps').textContent = `${d.avg_fps}`;
            document.getElementById('kpiInference').textContent = `${d.avg_inference_ms} ms`;
            document.getElementById('kpiFrames').textContent = d.total_frames.toLocaleString();
            document.getElementById('kpiDetections').textContent = d.total_detections.toLocaleString();
            document.getElementById('kpiApiCalls').textContent = d.total_api_calls.toLocaleString();
            document.getElementById('kpiModel').textContent = d.model_path;

            // Line Charts
            updateLineChart(cpuChart, d.cpu_history);
            updateLineChart(ramChart, d.ram_history);
            updateLineChart(inferenceChart, d.inference_history);
            updateLineChart(fpsChart, d.fps_history);
            updateLineChart(apiChart, d.api_latencies);

            // Class Distribution Bar Chart
            const classes = Object.keys(d.detection_class_counts);
            const counts = Object.values(d.detection_class_counts);
            classChart.data.labels = classes;
            classChart.data.datasets[0].data = counts;
            classChart.update('none');

            // Settings page info panel
            document.getElementById('infoModel').textContent = d.model_path;
            document.getElementById('infoTtl').textContent = d.ttl;
            document.getElementById('infoCpu').textContent = `${d.cpu_percent}%`;
            document.getElementById('infoRam').textContent = `${d.ram_used_gb} / ${d.ram_total_gb} GB`;
            document.getElementById('infoFrames').textContent = d.total_frames.toLocaleString();

        } catch (err) {
            console.error('Diagnostics fetch error:', err);
        }
    }

    // Poll diagnostics every 1.2 seconds
    setInterval(fetchDiagnostics, 1200);
    fetchDiagnostics(); // initial fetch

    // ─── Settings Controls ──────────────────────────────────────────────────────
    const confSlider = document.getElementById('confSlider');
    const confValue = document.getElementById('confValue');
    const toggleBoxes = document.getElementById('toggleBoxes');
    const toggleLabels = document.getElementById('toggleLabels');
    const saveBtn = document.getElementById('saveSettings');
    const saveFeedback = document.getElementById('saveFeedback');

    // Sync slider display
    confSlider.addEventListener('input', () => {
        confValue.textContent = `${confSlider.value}%`;
    });

    // Load current settings from server on page load
    async function loadSettings() {
        try {
            const res = await fetch('/api/settings');
            if (!res.ok) return;
            const cfg = await res.json();
            confSlider.value = Math.round(cfg.confidence_threshold * 100);
            confValue.textContent = `${confSlider.value}%`;
            toggleBoxes.checked = cfg.show_boxes;
            toggleLabels.checked = cfg.show_labels;
        } catch (err) {
            console.error('Settings load error:', err);
        }
    }
    loadSettings();

    // Save settings
    saveBtn.addEventListener('click', async () => {
        const payload = {
            confidence_threshold: parseInt(confSlider.value) / 100,
            show_boxes: toggleBoxes.checked,
            show_labels: toggleLabels.checked
        };

        try {
            const res = await fetch('/api/settings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (res.ok) {
                saveFeedback.textContent = '✓ Settings applied successfully';
                saveFeedback.style.opacity = '1';
                setTimeout(() => { saveFeedback.style.opacity = '0'; }, 3000);
            }
        } catch (err) {
            saveFeedback.textContent = '✗ Failed to apply settings';
            saveFeedback.style.color = '#f43f5e';
            console.error('Settings save error:', err);
        }
    });

});
