// Register PWA Service Worker for Mobile Installability
if ('serviceWorker' in navigator) {
	window.addEventListener('load', () => {
		navigator.serviceWorker
			.register('/sw.js')
			.then(reg => console.log('Service Worker registered successfully:', reg.scope))
			.catch(err => console.log('Service Worker registration failed:', err));
	});
}

// Elements
const systemStatusEl = document.getElementById('system-status');
const configCardListEl = document.getElementById('config-card-list');
const btnStart = document.getElementById('btn-start');
const btnStop = document.getElementById('btn-stop');
const btnRestart = document.getElementById('btn-restart');
const messageBox = document.getElementById('message-box');

const cpuValEl = document.getElementById('cpu-val');
const cpuProgressEl = document.getElementById('cpu-progress');
const cpuTempValEl = document.getElementById('cpu-temp-val');

const ssdValEl = document.getElementById('ssd-val');
const ssdProgressEl = document.getElementById('ssd-progress');
const ssdLayoutValEl = document.getElementById('ssd-layout-val');

const servicesGridEl = document.getElementById('services-grid');
const logsTerminalEl = document.getElementById('logs-terminal');

// Modal Elements
const confirmationModal = document.getElementById('confirmation-modal');
const modalBtnCancel = document.getElementById('modal-btn-cancel');
const modalBtnConfirm = document.getElementById('modal-btn-confirm');
const modalDescText = document.getElementById('modal-desc-text');

// State
let allConfigs = [];
let currentActiveConfigName = '';
let focusedConfigName = null;
let currentSystemStatus = 'inactive';
let latestDownloadProgress = null;
let selectedConfigNamePending = '';
let isSpeedTesting = {};
let speedTestResults = {};

// Show message alert
function showMessage(msg, isError = false) {
	messageBox.className = 'message-box ' + (isError ? 'error' : 'success');
	messageBox.innerText = msg;
	setTimeout(() => {
		messageBox.style.display = 'none';
	}, 5000);
}

// Format Disk usage string
function formatDiskLayout(ssd) {
	if (!ssd || ssd.total_gb === 'N/A') return 'Disk Layout: N/A';
	// Standard format: "79G / 231G (Free: 140G)"
	const used = ssd.used_gb;
	const total = ssd.total_gb;
	const free = ssd.free_gb;
	return `${used} / ${total} (Free: ${free})`;
}

// Fetch stats and update UI
async function updateStats() {
	try {
		const response = await fetch('/stats');
		if (!response.ok) throw new Error('Network error fetching stats');
		const data = await response.json();

		allConfigs = data.configs || [];
		currentActiveConfigName = data.selected_config || '';
		currentSystemStatus = data.service_status || 'inactive';
		latestDownloadProgress = data.download_progress || null;

		if (!focusedConfigName && currentActiveConfigName) {
			focusedConfigName = currentActiveConfigName;
		}

		// 1. System overall status pill
		let isStarting = false;
		if (currentSystemStatus === 'active') {
			// Check if all services are offline (still starting)
			const allOffline = data.services && data.services.length > 0 && data.services.every(s => s.metrics.status === 'offline');
			if (allOffline) {
				isStarting = true;
			}
		}

		if (currentSystemStatus === 'activating' || isStarting) {
			systemStatusEl.className = 'system-status-pill status-starting';
			systemStatusEl.innerText = isStarting ? 'Engine: Loading Models...' : 'System: Starting...';
		} else if (currentSystemStatus === 'active') {
			systemStatusEl.className = 'system-status-pill status-active';
			systemStatusEl.innerText = 'System: Active';
		} else if (currentSystemStatus === 'failed') {
			systemStatusEl.className = 'system-status-pill status-failed';
			systemStatusEl.innerText = 'System: Failed';
		} else {
			systemStatusEl.className = 'system-status-pill status-inactive';
			systemStatusEl.innerText = 'System: Inactive';
		}

		// 2. Button states & visibility conditions
		if (currentSystemStatus === 'active') {
			btnStart.style.display = 'none';
			btnStop.style.display = 'inline-block';
			btnRestart.style.display = 'inline-block';
			btnStart.disabled = true;
			btnStop.disabled = false;
			btnRestart.disabled = false;
		} else if (currentSystemStatus === 'inactive' || currentSystemStatus === 'failed') {
			btnStart.style.display = 'inline-block';
			btnStop.style.display = 'none';
			btnRestart.style.display = 'none';
			btnStart.disabled = false;
			btnStop.disabled = true;
			btnRestart.disabled = true;
		} else {
			// activating, deactivating, etc.
			btnStart.style.display = 'none';
			btnStop.style.display = 'none';
			btnRestart.style.display = 'none';
		}

		// 3. Render selectable Config Cards
		renderConfigCards();

		// 4. Render CPU and SSD
		if (data.cpu) {
			cpuValEl.innerText = `${data.cpu.usage_percentage}%`;
			cpuProgressEl.style.width = `${data.cpu.usage_percentage}%`;
			cpuTempValEl.innerText = data.cpu.temperature_celsius ? `${data.cpu.temperature_celsius}°C` : 'N/A';
		}

		if (data.ssd) {
			ssdValEl.innerText = `${data.ssd.use_percentage}%`;
			ssdProgressEl.style.width = `${data.ssd.use_percentage}%`;
			ssdLayoutValEl.innerText = formatDiskLayout(data.ssd);
		}

		// 5. Render separate Dynamic Service Cards
		renderServiceCards(data.services, data.gpus, isStarting);
	} catch (err) {
		console.error(err);
		systemStatusEl.className = 'system-status-pill status-failed';
		systemStatusEl.innerText = 'System: Disconnected';
	}
}

// Render available configuration cards
function renderConfigCards() {
	if (!allConfigs || allConfigs.length === 0) return;

	configCardListEl.innerHTML = '';
	allConfigs.forEach(cfg => {
		const isSelected = cfg.name === currentActiveConfigName;
		const isFocused = cfg.name === focusedConfigName;
		const isRunningState = isSelected && (currentSystemStatus === 'active' || currentSystemStatus === 'activating');

		const card = document.createElement('div');
		card.className = `config-card${isSelected ? ' selected' : ''}${isFocused ? ' focused' : ''}${isRunningState ? ' active-running' : ''}`;

		// Header
		const cardHeader = document.createElement('div');
		cardHeader.className = 'config-card-header';

		const titleSpan = document.createElement('span');
		titleSpan.className = 'config-name';
		titleSpan.textContent = cfg.name;
		cardHeader.appendChild(titleSpan);

		const badgesContainer = document.createElement('div');
		badgesContainer.style.display = 'flex';
		badgesContainer.style.gap = '6px';
		badgesContainer.style.alignItems = 'center';

		if (isSelected) {
			const badgeActive = document.createElement('span');
			badgeActive.className = 'badge-active';
			badgeActive.textContent = 'Active';
			badgesContainer.appendChild(badgeActive);
		}

		cardHeader.appendChild(badgesContainer);

		// Description
		const cardDesc = document.createElement('div');
		cardDesc.className = 'config-card-desc';
		cardDesc.innerText = cfg.description || '';

		card.appendChild(cardHeader);
		card.appendChild(cardDesc);

		// Action Buttons (shown when focused)
		if (isFocused) {
			const actionsDiv = document.createElement('div');
			actionsDiv.className = 'config-card-actions';

			const isEngineBusy = currentSystemStatus === 'active' || currentSystemStatus === 'activating';

			if (!isSelected) {
				const switchBtn = document.createElement('button');
				switchBtn.className = 'btn-switch-config';
				switchBtn.disabled = isEngineBusy;
				switchBtn.textContent = isEngineBusy ? 'Stop vLLM to Switch' : 'Switch to this model';
				switchBtn.addEventListener('click', e => {
					e.stopPropagation();
					if (!isEngineBusy) {
						applyConfigSelection(cfg.name, false);
					}
				});
				actionsDiv.appendChild(switchBtn);
			}

			const isDownloading = latestDownloadProgress && latestDownloadProgress.active;

			if (cfg.weights_downloaded && !isDownloading) {
				const deleteBtn = document.createElement('button');
				deleteBtn.className = 'btn-delete-weights';
				deleteBtn.title = 'Delete model weights';
				deleteBtn.disabled = isEngineBusy;

				const weightSizeNum = parseFloat(cfg.weights_size_gb) || 0;
				const formattedSize = `${weightSizeNum.toFixed(1)} Go`;

				deleteBtn.innerHTML = `<span class="material-symbols-outlined">delete</span> ${formattedSize}`;
				deleteBtn.addEventListener('click', e => {
					e.stopPropagation();
					if (!isEngineBusy) {
						handleDeleteWeights(cfg);
					}
				});
				actionsDiv.appendChild(deleteBtn);
			}

			if (actionsDiv.children.length > 0) {
				card.appendChild(actionsDiv);
			}
		}

		// Inline Download Progress Bar
		if (latestDownloadProgress && latestDownloadProgress.active) {
			const isDownloadingCard = isSelected || (latestDownloadProgress.model && latestDownloadProgress.model.includes(cfg.model));
			if (isDownloadingCard) {
				const p = latestDownloadProgress;
				const dlDownloaded = (parseFloat(p.downloaded_gb) || 0).toFixed(1);
				const dlTotal = (parseFloat(p.total_gb) || 0).toFixed(1);
				const dlContainer = document.createElement('div');
				dlContainer.className = 'card-download-progress';
				dlContainer.innerHTML = `
					<div class="card-download-header">
						<span class="card-download-title"><span class="card-download-spinner"></span> ${p.stage || 'Downloading Weights'}</span>
						<span class="card-download-percent">${p.percent || 0}%</span>
					</div>
					<div class="card-progress-bar-bg">
						<div class="card-progress-bar-fill" style="width: ${p.percent || 0}%"></div>
					</div>
					<div class="card-download-details">
						<span>${dlDownloaded} / ${dlTotal} Go</span>
						<span>${p.speed || '0 MB/s'}</span>
					</div>
				`;
				card.appendChild(dlContainer);
			}
		}

		// Event listener for card focus selection
		card.addEventListener('click', () => handleConfigCardClick(cfg.name));

		configCardListEl.appendChild(card);
	});
}

// Handle card click (focusing only)
function handleConfigCardClick(configName) {
	focusedConfigName = configName;
	renderConfigCards();
}

// Handle weight deletion request
async function handleDeleteWeights(cfg) {
	const weightSizeNum = parseFloat(cfg.weights_size_gb) || 0;
	const formattedSize = `${weightSizeNum.toFixed(1)} Go`;
	if (!confirm(`Are you sure you want to delete local model weights for "${cfg.name}"?\nThis will remove cached files (${formattedSize}) from disk.`)) {
		return;
	}
	showMessage(`Deleting model weights for "${cfg.name}"...`);
	try {
		const response = await fetch('/api/configs/delete-weights', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ name: cfg.name })
		});
		const data = await response.json();
		if (data.success) {
			showMessage(data.message || 'Model weights deleted successfully.');
			updateStats();
		} else {
			showMessage(data.error || 'Failed to delete weights.', true);
		}
	} catch (err) {
		showMessage('Error deleting model weights.', true);
	}
}

// Confirm or cancel modal handlers
modalBtnCancel.onclick = () => {
	confirmationModal.style.display = 'none';
	selectedConfigNamePending = '';
};

modalBtnConfirm.onclick = async () => {
	confirmationModal.style.display = 'none';
	if (selectedConfigNamePending) {
		await applyConfigSelection(selectedConfigNamePending, true);
		selectedConfigNamePending = '';
	}
};

// Send selection POST request
async function applyConfigSelection(configName, shouldRestart) {
	showMessage(`Changing active configuration to "${configName}"...`);
	try {
		const response = await fetch('/api/configs/select', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ name: configName })
		});
		const data = await response.json();

		if (data.success) {
			if (shouldRestart) {
				showMessage('Restarting vLLM engine to apply new profile...');
				await fetch('/api/vllm/restart', { method: 'POST' });
			} else {
				showMessage('Configuration updated successfully!');
			}
			updateStats();
		} else {
			showMessage(data.error || 'Failed to update configuration', true);
		}
	} catch (err) {
		showMessage('Error communicating with backend', true);
	}
}

// Render dynamic service cards
function renderServiceCards(services, systemGpus, isStartingGlobal) {
	if (!services || services.length === 0) {
		servicesGridEl.innerHTML = `
      <div class="service-card" style="grid-column: 1 / -1; align-items: center; justify-content: center; padding: 40px; color: var(--color-gray);">
        <span>No active models found. Start the vLLM engine to launch configured services.</span>
      </div>
    `;
		return;
	}

	const formatVram = mb => {
		if (typeof mb !== 'number') mb = parseFloat(mb) || 0;
		return (mb / 1024).toFixed(1) + 'GB';
	};

	const formatK = num => {
		if (num === null || num === undefined || num === '') return 'N/A';
		const parsed = parseFloat(num);
		if (isNaN(parsed)) return 'N/A';
		if (parsed < 1000) return parsed.toString();
		return (parsed / 1000).toFixed(1) + 'K';
	};

	servicesGridEl.innerHTML = '';
	services.forEach(srv => {
		const metrics = srv.metrics;
		const isOffline = metrics.status === 'offline';

		const card = document.createElement('div');
		// If global engine is starting or this service is offline but engine is active, mark starting-dashed
		const showDashed = isOffline && (currentSystemStatus === 'activating' || currentSystemStatus === 'active');
		card.className = `service-card ${showDashed ? 'starting-dashed' : ''}`;

		// Context stats format
		let contextStats = 'Offline';
		if (!isOffline) {
			const used = metrics.current_context_tokens_total;
			const total = metrics.max_context_tokens_gpu;
			const percentage = metrics.gpu_cache_usage_percentage;
			contextStats = `${formatK(used)} / ${formatK(total)} (${percentage}%)`;
		}

		// Model name is the title of the card. Port is placed underneath.
		const modelName = srv.parameters.model || srv.vllm_arguments.model || 'vLLM Model';
		const headerRow = document.createElement('div');
		headerRow.className = 'service-card-header';
		headerRow.innerHTML = `
      <div class="service-card-title">${modelName}</div>
      <div class="service-card-port">PORT ${srv.port}</div>
    `;
		card.appendChild(headerRow);

		// Service Parameters
		const paramsGrid = document.createElement('div');
		paramsGrid.className = 'service-parameters';
		paramsGrid.innerHTML = `
      <div class="param-item">
        <span class="label">Tensor Parallel (TP)</span>
        <span class="value">${srv.parameters.tensor_parallel_size || srv.vllm_arguments.tensor_parallel_size || 1}</span>
      </div>
      <div class="param-item">
        <span class="label">Max Model Len</span>
        <span class="value">${formatK(srv.parameters.max_model_len || srv.vllm_arguments.max_model_len)}</span>
      </div>
      <div class="param-item">
        <span class="label">KV Cache Dtype</span>
        <span class="value">${srv.parameters.kv_cache_dtype || srv.vllm_arguments.kv_cache_dtype || 'N/A'}</span>
      </div>
      <div class="param-item">
        <span class="label">Context Cache Usage</span>
        <span class="value" style="${!isOffline ? 'color: var(--color-green); font-weight: 700;' : ''}">${contextStats}</span>
      </div>
    `;
		card.appendChild(paramsGrid);

		// GPUs metrics from CUDA_VISIBLE_DEVICES
		const cudaDevices = srv.cuda_visible_devices || '0,1';
		const deviceIndices = cudaDevices.split(',').map(x => parseInt(x.trim(), 10));

		const gpuContainer = document.createElement('div');
		gpuContainer.className = 'service-gpus-container';

		deviceIndices.forEach(idx => {
			const gpu = systemGpus.find(g => g.index === idx);
			if (gpu) {
				const vramPct = gpu.memory_total ? (gpu.memory_used / gpu.memory_total) * 100 : 0;
				const gpuRow = document.createElement('div');
				gpuRow.className = 'gpu-metric-row';
				gpuRow.innerHTML = `
          <div class="gpu-name-row">
            <span>GPU ${gpu.index}: ${gpu.name}</span>
            <span class="temperature-badge">
              <span>Temp:</span>
              <span class="temp-val">${gpu.temperature}°C</span>
            </span>
          </div>
          <div class="progress-bar-container" style="height: 6px;">
            <div class="progress-bar gpu-bar" style="width: ${vramPct}%;"></div>
          </div>
          <div class="gpu-stats-mini">
            <span>GPU Load: ${gpu.utilization}%</span>
            <span>VRAM: ${formatVram(gpu.memory_used)} / ${formatVram(gpu.memory_total)}</span>
          </div>
        `;
				gpuContainer.appendChild(gpuRow);
			}
		});
		card.appendChild(gpuContainer);

		// Speed Test section
		const speedTestSec = document.createElement('div');
		speedTestSec.className = 'speed-test-section';

		const isTesting = isSpeedTesting[srv.port];
		const testResultHtml = speedTestResults[srv.port] || '';
		const testResultStyle = testResultHtml ? 'display: block;' : 'display: none;';

		const isImage = srv.type === 'image';
		const useAppButtonHtml = isImage ? `<button class="btn btn-use-app" ${isOffline ? 'disabled' : ''} onclick="openImageApp(${srv.port}, '${encodeURIComponent(modelName)}')">Use App</button>` : '';

		speedTestSec.innerHTML = `
      <div style="display: flex; gap: 8px; flex-wrap: wrap;">
        <button class="btn btn-speed" ${isOffline || isTesting ? 'disabled' : ''} onclick="triggerSpeedTest(${srv.port})">
          ${isTesting ? 'Testing...' : `Test Speed (Port ${srv.port})`}
        </button>
        ${useAppButtonHtml}
      </div>
      <div id="speed-test-res-${srv.port}" class="speed-test-result" style="${testResultStyle}">
        ${testResultHtml || '<!-- Filled dynamically -->'}
      </div>
    `;
		card.appendChild(speedTestSec);

		servicesGridEl.appendChild(card);
	});
}

// Trigger speed test for a single service port
async function triggerSpeedTest(port) {
	isSpeedTesting[port] = true;
	speedTestResults[port] = `
    <div style="font-size: 12px; color: #f59e0b; display: flex; align-items: center; gap: 8px;">
      <svg style="animation: spin 1s infinite linear; width: 14px; height: 14px;" viewBox="0 0 24 24">
        <path fill="currentColor" d="M12 4V2C6.48 2 2 6.48 2 12h2c0-4.41 3.59-8 8-8zm0 16v2c5.52 0 10-4.48 10-10h-2c0 4.41-3.59 8-8 8z"/>
      </svg>
      <span>Running streaming prompt latency test...</span>
    </div>
  `;
	updateStats(); // reload button states and loading message immediately

	try {
		const response = await fetch('/api/vllm/test-speed', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ port: port })
		});

		let data;
		try {
			data = await response.json();
		} catch (parseErr) {
			throw new Error(`Server returned status ${response.status}`);
		}

		isSpeedTesting[port] = false;

		if (response.ok && data.success && data.results && data.results.length > 0) {
			const resultObj = data.results[0];
			const stats = resultObj.stats;
			const isImage = resultObj.type === 'image';

			if (isImage) {
				// Render image generation time formatted as "4.6s"
				const genTimeSec = stats.generation_time_s !== undefined ? stats.generation_time_s : stats.ttft_ms / 1000;
				speedTestResults[port] = `
          <div class="speed-metric-grid">
            <div class="speed-metric-item" style="grid-column: span 2;">
              <span class="label">Generation Time</span>
              <span class="val">${genTimeSec.toFixed(1)}s</span>
            </div>
          </div>
        `;
			} else {
				// Render text model token speed and TTFT metrics
				speedTestResults[port] = `
          <div class="speed-metric-grid">
            <div class="speed-metric-item">
              <span class="label">Time to First Token (TTFT)</span>
              <span class="val">${stats.ttft_ms.toFixed(1)} ms</span>
            </div>
            <div class="speed-metric-item">
              <span class="label">Token Speed</span>
              <span class="val">${stats.tokens_per_second.toFixed(2)} tok/sec</span>
            </div>
          </div>
        `;
			}
		} else {
			const errMsg = data && data.error ? data.error : `Status ${response.status}`;
			speedTestResults[port] = `<span style="color: var(--color-red); font-size: 12px;">Benchmark failed: ${errMsg}. Make sure the service is online and ready.</span>`;
		}
	} catch (err) {
		isSpeedTesting[port] = false;
		speedTestResults[port] = `<span style="color: var(--color-red); font-size: 12px;">Network error triggering benchmark: ${err.message || err}</span>`;
	}

	updateStats();
}

function openImageApp(port, encodedModelName) {
	const modelName = decodeURIComponent(encodedModelName);
	window.open(`/image-gen.html?port=${port}&model=${encodeURIComponent(modelName)}`, '_blank');
}

// Load logs from journalctl
async function loadLogs() {
	try {
		const response = await fetch('/api/vllm/logs?lines=100');
		if (!response.ok) throw new Error('Network error fetching logs');
		const data = await response.json();
		if (data.success) {
			const atBottom = logsTerminalEl.scrollHeight - logsTerminalEl.scrollTop === logsTerminalEl.clientHeight;
			logsTerminalEl.innerText = data.logs || 'No log messages available.';
			if (atBottom || logsTerminalEl.scrollTop === 0) {
				logsTerminalEl.scrollTop = logsTerminalEl.scrollHeight;
			}
		} else {
			logsTerminalEl.innerText = 'Failed to fetch logs: ' + (data.error || 'Unknown error');
		}
	} catch (err) {
		logsTerminalEl.innerText = 'Failed to fetch daemon logs from server.';
	}
}

// Wire system controls
btnStart.onclick = async () => {
	showMessage('Sending START signal to vLLM service...');
	try {
		const res = await fetch('/api/vllm/start', { method: 'POST' });
		const data = await res.json();
		if (data.success) {
			showMessage('vLLM service started successfully! Models are loading.');
		} else {
			showMessage(data.error || 'Failed to start vLLM service', true);
		}
		updateStats();
	} catch (e) {
		showMessage('Error starting vLLM service', true);
	}
};

btnStop.onclick = async () => {
	showMessage('Sending STOP signal to vLLM service...');
	try {
		const res = await fetch('/api/vllm/stop', { method: 'POST' });
		const data = await res.json();
		if (data.success) {
			showMessage('vLLM service stopped successfully.');
		} else {
			showMessage(data.error || 'Failed to stop vLLM service', true);
		}
		updateStats();
	} catch (e) {
		showMessage('Error stopping vLLM service', true);
	}
};

btnRestart.onclick = async () => {
	showMessage('Sending RESTART signal to vLLM service...');
	try {
		const res = await fetch('/api/vllm/restart', { method: 'POST' });
		const data = await res.json();
		if (data.success) {
			showMessage('vLLM service restarted successfully.');
		} else {
			showMessage(data.error || 'Failed to restart vLLM service', true);
		}
		updateStats();
	} catch (e) {
		showMessage('Error restarting vLLM service', true);
	}
};

// Polling interval
setInterval(updateStats, 2000);
setInterval(loadLogs, 4000);

// Init
updateStats();
loadLogs();
