/**
 * Cortana Voice Assistant — Dashboard JavaScript
 * Handles recording, WebSocket communication, and chart rendering
 */

// ─── Toast Notifications ────────────────────────────────────
function showToast(type, title, message) {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const icons = { success: '✅', error: '❌', info: 'ℹ️' };
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span class="toast-icon">${icons[type] || 'ℹ️'}</span>
        <div class="toast-body">
            <div class="toast-title">${title}</div>
            <div class="toast-message">${message}</div>
        </div>
    `;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(100%)';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ─── Audio Recording ────────────────────────────────────────
class AudioRecorder {
    constructor() {
        this.mediaRecorder = null;
        this.audioChunks = [];
        this.stream = null;
        this.isRecording = false;
        this.startTime = null;
        this.timerInterval = null;
    }

    async start() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: 16000,
                    channelCount: 1,
                    echoCancellation: false,
                    autoGainControl: false,
                    noiseSuppression: false
                }
            });
            
            this.audioChunks = [];
            this.mediaRecorder = new MediaRecorder(this.stream, {
                mimeType: 'audio/webm;codecs=opus'
            });
            
            this.mediaRecorder.ondataavailable = (e) => {
                if (e.data.size > 0) {
                    this.audioChunks.push(e.data);
                }
            };

            this.mediaRecorder.start(100); // Collect every 100ms
            this.isRecording = true;
            this.startTime = Date.now();

            return true;
        } catch (err) {
            console.error('Error accessing microphone:', err);
            showToast('error', 'Microphone Error', 'Could not access your microphone. Please check permissions.');
            return false;
        }
    }

    stop() {
        return new Promise((resolve) => {
            if (!this.mediaRecorder || this.mediaRecorder.state === 'inactive') {
                resolve(null);
                return;
            }
            
            this.mediaRecorder.onstop = () => {
                const audioBlob = new Blob(this.audioChunks, { type: 'audio/webm' });
                this.isRecording = false;
                
                if (this.stream) {
                    this.stream.getTracks().forEach(track => track.stop());
                }
                
                if (this.timerInterval) {
                    clearInterval(this.timerInterval);
                }
                
                resolve(audioBlob);
            };
            
            this.mediaRecorder.stop();
        });
    }

    getElapsedTime() {
        if (!this.startTime) return '0:00';
        const elapsed = Math.floor((Date.now() - this.startTime) / 1000);
        const mins = Math.floor(elapsed / 60);
        const secs = elapsed % 60;
        return `${mins}:${secs.toString().padStart(2, '0')}`;
    }
}

// ─── Registration Page Logic ────────────────────────────────
const registrationState = {
    recorder: new AudioRecorder(),
    samples: [],
    currentSample: 0,
    totalSamples: 5,
    timerInterval: null
};

async function startEnrollmentRecording() {
    const btn = document.getElementById('record-btn');
    const status = document.getElementById('recording-status');
    const timer = document.getElementById('recording-timer');
    const progress = document.getElementById('enrollment-progress');
    const indicator = document.getElementById('recording-indicator');

    if (registrationState.recorder.isRecording) {
        // Stop recording
        const blob = await registrationState.recorder.stop();
        if (registrationState.timerInterval) {
            clearInterval(registrationState.timerInterval);
        }
        
        if (blob) {
            registrationState.samples.push(blob);
            registrationState.currentSample++;
            
            // Update progress
            updateEnrollmentProgress();
            
            if (registrationState.currentSample >= registrationState.totalSamples) {
                btn.textContent = '📤 Submit Voice Samples';
                btn.onclick = submitEnrollment;
                status.textContent = `All ${registrationState.totalSamples} samples recorded! Click to submit.`;
                if (indicator) indicator.style.display = 'none';
                updateReRecordButton();
                showToast('success', 'Recording Complete', 'All voice samples captured successfully!');
            } else {
                btn.innerHTML = '🎤 Record Sample ' + (registrationState.currentSample + 1);
                status.textContent = `Sample ${registrationState.currentSample} of ${registrationState.totalSamples} captured.`;
                if (indicator) indicator.style.display = 'none';
                updateReRecordButton();
            }
        }
        
        btn.classList.remove('btn-danger');
        btn.classList.add('btn-primary');
    } else {
        // Start recording
        const started = await registrationState.recorder.start();
        if (started) {
            btn.innerHTML = '⏹ Stop Recording';
            btn.classList.remove('btn-primary');
            btn.classList.add('btn-danger');
            status.textContent = `Recording sample ${registrationState.currentSample + 1} of ${registrationState.totalSamples}... Speak naturally for ~5 seconds.`;
            if (indicator) indicator.style.display = 'flex';
            
            // Hide re-record while recording
            document.getElementById('rerecord-btn').style.display = 'none';
            
            // Start timer
            registrationState.timerInterval = setInterval(() => {
                if (timer) timer.textContent = registrationState.recorder.getElapsedTime();
            }, 100);

            // Auto-stop after 6 seconds
            setTimeout(async () => {
                if (registrationState.recorder.isRecording) {
                    await startEnrollmentRecording(); // Toggle stop
                }
            }, 6000);
        }
    }
}

function updateEnrollmentProgress() {
    const steps = document.querySelectorAll('.step');
    steps.forEach((step, i) => {
        if (i < registrationState.currentSample) {
            step.classList.remove('active');
            step.classList.add('completed');
        } else if (i === registrationState.currentSample) {
            step.classList.add('active');
            step.classList.remove('completed');
        } else {
            step.classList.remove('active', 'completed');
        }
    });
}

function updateReRecordButton() {
    const btnId = document.getElementById('rerecord-btn');
    if (!btnId) return;
    
    // Show only if at least 1 sample is done, and limit hit or not recording
    if (registrationState.currentSample > 0) {
        btnId.style.display = 'inline-flex';
    } else {
        btnId.style.display = 'none';
    }
}

function reRecordLastSample() {
    if (registrationState.currentSample === 0) return;
    
    // Remove last sample
    registrationState.samples.pop();
    registrationState.currentSample--;
    
    const btn = document.getElementById('record-btn');
    const status = document.getElementById('recording-status');
    
    btn.innerHTML = '🎤 Record Sample ' + (registrationState.currentSample + 1);
    btn.disabled = false;
    btn.onclick = startEnrollmentRecording;
    status.textContent = `Sample ${registrationState.currentSample} deleted. Ready to re-record sample ${registrationState.currentSample + 1}.`;
    
    updateEnrollmentProgress();
    updateReRecordButton();
}

async function submitEnrollment() {
    const name = document.getElementById('speaker-name').value.trim();
    const email = document.getElementById('speaker-email')?.value.trim() || '';
    
    if (!name) {
        showToast('error', 'Name Required', 'Please enter a name for the speaker.');
        return;
    }
    
    if (registrationState.samples.length < registrationState.totalSamples) {
        showToast('error', 'Samples Required', `Please record all ${registrationState.totalSamples} voice samples.`);
        return;
    }
    
    const btn = document.getElementById('record-btn');
    btn.textContent = '⏳ Processing...';
    btn.disabled = true;
    
    // Upload samples
    const formData = new FormData();
    formData.append('name', name);
    formData.append('email', email);
    
    registrationState.samples.forEach((blob, i) => {
        formData.append(`sample_${i}`, blob, `sample_${i}.webm`);
    });
    
    try {
        const response = await fetch('/api/enroll', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast('success', 'Enrollment Successful', `${name} has been registered!`);
            
            // Show results
            const resultsDiv = document.getElementById('enrollment-results');
            if (resultsDiv) {
                resultsDiv.style.display = 'block';
                resultsDiv.innerHTML = `
                    <h3>Enrollment Results</h3>
                    ${Object.entries(result.results).map(([algo, status]) => `
                        <div class="log-entry">
                            <span class="algo-badge ${algo.toLowerCase().replace(/[^a-z]/g, '')}">${algo}</span>
                            <span class="log-msg ${status === 'success' ? 'success' : 'error'}">${status}</span>
                        </div>
                    `).join('')}
                    ${email ? `<p style="margin-top: 1rem; color: var(--text-secondary);">
                        <a href="/api/auth_calendar/${encodeURIComponent(name)}" class="btn btn-sm btn-primary" style="margin-top: 0.5rem;">
                            🔗 Link Google Calendar
                        </a>
                    </p>` : ''}
                `;
            }
            
            // Reset
            setTimeout(() => {
                registrationState.samples = [];
                registrationState.currentSample = 0;
                btn.textContent = '🎤 Record Sample 1';
                btn.disabled = false;
                btn.onclick = startEnrollmentRecording;
                btn.classList.remove('btn-danger');
                btn.classList.add('btn-primary');
                updateEnrollmentProgress();
                updateReRecordButton();
                fetchSpeakers();
            }, 2000);
        } else {
            showToast('error', 'Enrollment Failed', result.error || 'Unknown error occurred.');
            btn.textContent = '📤 Retry Submit';
            btn.disabled = false;
        }
    } catch (err) {
        showToast('error', 'Network Error', 'Could not connect to the server.');
        btn.textContent = '📤 Retry Submit';
        btn.disabled = false;
    }
}

// ─── Registered Speakers Logic ────────────────────────────────
async function fetchSpeakers() {
    const listDiv = document.getElementById('speakers-list');
    if (!listDiv) return;
    
    try {
        const response = await fetch('/api/speakers');
        const speakers = await response.json();
        
        if (speakers.length === 0) {
            listDiv.innerHTML = `<p style="text-align: center; color: var(--text-muted); font-size: 0.875rem; padding: 1rem;">No speakers registered yet.</p>`;
            return;
        }
        
        listDiv.innerHTML = speakers.map(spk => `
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.75rem.5rem; border-bottom: 1px solid rgba(255,255,255,0.1);">
                <div>
                    <strong>${spk.name}</strong>
                    ${spk.email ? `<span style="font-size: 0.75rem; color: var(--text-muted); margin-left: 0.5rem;">(${spk.email})</span>` : ''}
                </div>
                <div>
                    <button class="btn btn-sm btn-primary" onclick="retrainSpeaker('${spk.name}')" title="Retrain Models" style="margin-right: 0.5rem;">🔄 Retrain</button>
                    <button class="btn btn-sm btn-danger" onclick="deleteSpeaker('${spk.name}')" title="Delete Speaker">🗑 Delete</button>
                </div>
            </div>
        `).join('');
    } catch (e) {
        listDiv.innerHTML = `<p style="text-align: center; color: #f87171; font-size: 0.875rem;">Failed to load speakers.</p>`;
    }
}

async function deleteSpeaker(name) {
    if (!confirm(`Are you sure you want to completely delete the voice profile and models for '${name}'?`)) {
        return;
    }
    
    try {
        const response = await fetch(`/api/speakers/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const result = await response.json();
        
        if (result.success) {
            showToast('success', 'Deleted', `Speaker ${name} was deleted.`);
            fetchSpeakers();
        } else {
            showToast('error', 'Error', result.error || 'Failed to delete speaker');
        }
    } catch (e) {
        showToast('error', 'Network Error', 'Could not connect to server.');
    }
}

async function retrainSpeaker(name) {
    showToast('info', 'Retraining Started', `Retraining all models for '${name}'. This will take a few seconds...`);
    
    try {
        const response = await fetch(`/api/speakers/${encodeURIComponent(name)}/retrain`, { method: 'POST' });
        const result = await response.json();
        
        if (result.success) {
            showToast('success', 'Retraining Complete', `Models for ${name} have been updated.`);
            fetchSpeakers();
        } else {
            showToast('error', 'Retraining Failed', result.error || 'Failed to retrain models.');
        }
    } catch (e) {
        showToast('error', 'Network Error', 'Could not connect to server or request timed out.');
    }
}

// ─── Assistant Page Logic ───────────────────────────────────
let assistantSocket = null;
let isAssistantActive = false;

function initAssistant() {
    // Connect via Socket.IO
    if (typeof io !== 'undefined') {
        assistantSocket = io();
        
        assistantSocket.on('connect', () => {
            addLog('Connected to Cortana server.', 'success');
        });
        
        assistantSocket.on('status', (data) => {
            updateAssistantStatus(data.status, data.detail);
        });
        
        assistantSocket.on('log', (data) => {
            addLog(data.message, data.type || 'info');
        });
        
        assistantSocket.on('identification', (data) => {
            updateIdentificationResults(data);
        });
        
        assistantSocket.on('response', (data) => {
            addLog(`Cortana: ${data.text}`, 'highlight');
        });
        
        assistantSocket.on('error', (data) => {
            addLog(`Error: ${data.message}`, 'error');
            showToast('error', 'Error', data.message);
        });
    }
}

function toggleAssistant() {
    const btn = document.getElementById('assistant-toggle');
    const waveform = document.querySelector('.waveform-bars');
    
    if (isAssistantActive) {
        // Stop
        isAssistantActive = false;
        btn.textContent = '▶ Start Assistant';
        btn.classList.remove('btn-danger');
        btn.classList.add('btn-primary');
        if (waveform) waveform.classList.add('idle');
        
        if (assistantSocket) {
            assistantSocket.emit('stop_assistant');
        }
        
        updateAssistantStatus('Idle', 'Click Start to activate Cortana');
    } else {
        // Start
        isAssistantActive = true;
        btn.textContent = '⏹ Stop Assistant';
        btn.classList.remove('btn-primary');
        btn.classList.add('btn-danger');
        if (waveform) waveform.classList.remove('idle');
        
        if (assistantSocket) {
            assistantSocket.emit('start_assistant');
        }
        
        updateAssistantStatus('Listening...', `Say "Hey Cortana" to begin`);
        addLog('Assistant activated. Listening for wake word...', 'info');
    }
}

function updateAssistantStatus(status, detail) {
    const statusText = document.getElementById('status-text');
    const statusDetail = document.getElementById('status-detail');
    
    if (statusText) statusText.textContent = status;
    if (statusDetail) statusDetail.textContent = detail || '';
}

function updateIdentificationResults(data) {
    const container = document.getElementById('live-results');
    if (!container) return;
    
    container.style.display = 'block';
    
    let html = `<div class="speaker-name" style="font-size: 1.25rem; margin-bottom: 1rem;">
        🎯 Identified: <strong>${data.best_speaker}</strong> 
        (${data.consensus}/${data.total_algorithms} agree)
    </div>`;
    
    html += '<table class="data-table"><thead><tr>';
    html += '<th>Algorithm</th><th>Prediction</th><th>Confidence</th><th>Time</th>';
    html += '</tr></thead><tbody>';
    
    (data.algorithm_results || []).forEach(r => {
        const algoClass = r.algorithm.toLowerCase().replace(/[^a-z]/g, '');
        const score = (r.confidence * 100).toFixed(1);
        html += `<tr>
            <td><span class="algo-badge ${algoClass}">${r.algorithm}</span></td>
            <td>${r.speaker}</td>
            <td>
                <span class="score-bar"><span class="score-bar-fill" style="width:${score}%"></span></span>
                ${score}%
            </td>
            <td>${(r.time_taken * 1000).toFixed(0)}ms</td>
        </tr>`;
    });
    
    html += '</tbody></table>';
    container.innerHTML = html;
}

function addLog(message, type = 'info') {
    const log = document.getElementById('assistant-log');
    if (!log) return;
    
    const now = new Date().toLocaleTimeString();
    const entry = document.createElement('div');
    entry.className = 'log-entry';
    entry.innerHTML = `
        <span class="log-time">${now}</span>
        <span class="log-msg ${type}">${message}</span>
    `;
    
    log.appendChild(entry);
    log.scrollTop = log.scrollHeight;
}

// ─── Analysis Page Logic ────────────────────────────────────
async function loadAnalysis() {
    try {
        const response = await fetch('/api/analysis');
        const data = await response.json();
        
        renderAnalysisStats(data);
        renderAccuracyChart(data.algorithm_accuracy);
        renderTimingChart(data.algorithm_timing);
        renderHistoryTable(data.history);
    } catch (err) {
        console.error('Failed to load analysis:', err);
    }
}

function renderAnalysisStats(data) {
    const stats = document.getElementById('analysis-stats');
    if (!stats) return;
    
    stats.innerHTML = `
        <div class="stat-card">
            <div class="stat-value">${data.total_identifications || 0}</div>
            <div class="stat-label">Total Identifications</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${Object.keys(data.algorithm_accuracy || {}).length}</div>
            <div class="stat-label">Algorithms</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${getAvgAccuracy(data.algorithm_accuracy)}%</div>
            <div class="stat-label">Avg Accuracy</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${getAvgTiming(data.algorithm_timing)}ms</div>
            <div class="stat-label">Avg Response Time</div>
        </div>
    `;
}

function getAvgAccuracy(acc) {
    if (!acc || Object.keys(acc).length === 0) return '0';
    const vals = Object.values(acc);
    return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1);
}

function getAvgTiming(timing) {
    if (!timing || Object.keys(timing).length === 0) return '0';
    const vals = Object.values(timing);
    return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(0);
}

function renderAccuracyChart(accuracy) {
    const ctx = document.getElementById('accuracy-chart');
    if (!ctx || !accuracy || typeof Chart === 'undefined') return;
    
    const labels = Object.keys(accuracy);
    const values = Object.values(accuracy);
    const colors = ['#63b3ed', '#b794f4', '#76e4f7', '#68d391'];
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Agreement with Consensus (%)',
                data: values,
                backgroundColor: colors.map(c => c + '33'),
                borderColor: colors,
                borderWidth: 2,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                title: { display: false }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#94a3b8', callback: v => v + '%' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#94a3b8', font: { size: 11 } }
                }
            }
        }
    });
}

function renderTimingChart(timing) {
    const ctx = document.getElementById('timing-chart');
    if (!ctx || !timing || typeof Chart === 'undefined') return;
    
    const labels = Object.keys(timing);
    const values = Object.values(timing);
    const colors = ['#63b3ed', '#b794f4', '#76e4f7', '#68d391'];
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Avg Processing Time (ms)',
                data: values,
                backgroundColor: colors.map(c => c + '33'),
                borderColor: colors,
                borderWidth: 2,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            plugins: {
                legend: { display: false },
                title: { display: false }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#94a3b8', callback: v => v + 'ms' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#94a3b8', font: { size: 11 } }
                }
            }
        }
    });
}

function renderHistoryTable(history) {
    const tbody = document.getElementById('history-tbody');
    if (!tbody || !history) return;
    
    if (history.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" style="text-align:center; color: var(--text-muted); padding: 2rem;">
            No identification history yet. Start the assistant and speak to begin collecting data.
        </td></tr>`;
        return;
    }
    
    tbody.innerHTML = history.reverse().slice(0, 30).map(entry => {
        const algos = (entry.algorithm_results || []).map(r => {
            const algoClass = r.algorithm.toLowerCase().replace(/[^a-z]/g, '');
            const score = (r.confidence * 100).toFixed(0);
            return `<span class="algo-badge ${algoClass}" title="${r.algorithm}: ${score}%">${score}%</span>`;
        }).join(' ');
        
        return `<tr>
            <td>${entry.timestamp || '-'}</td>
            <td><strong>${entry.identified_speaker || 'Unknown'}</strong></td>
            <td>${entry.consensus || 0}/${entry.total_algorithms || 4}</td>
            <td>${algos}</td>
        </tr>`;
    }).join('');
}

// ─── Noise Suppression Toggle ───────────────────────────────
async function toggleNoiseSuppression(checkbox) {
    try {
        const response = await fetch('/api/toggle_noise', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: checkbox.checked })
        });
        const result = await response.json();
        showToast('info', 'Noise Suppression', 
            result.enabled ? 'Noise suppression enabled' : 'Noise suppression disabled');
    } catch (err) {
        console.error('Failed to toggle noise suppression:', err);
    }
}

// ─── Auto-init on page load ─────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Init assistant page
    if (document.getElementById('assistant-log')) {
        initAssistant();
    }
    
    // Init analysis page
    if (document.getElementById('accuracy-chart')) {
        loadAnalysis();
    }
    
    // Init register page speakers list
    if (document.getElementById('speakers-list')) {
        fetchSpeakers();
    }
});
