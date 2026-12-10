import express from 'express';
import http from 'http';
import os from 'os';
import { exec, execSync } from 'child_process';
import fs from 'fs';
import path from 'path';

const app = express();
const PORT = process.env.PORT || 8000;

// Middleware to parse JSON bodies
app.use(express.json());

// Serve static UI elements from the web_view folder
app.use(express.static(path.resolve('web_view')));

// Function to find AMD/Intel CPU temperature
function getCpuTemperature() {
	try {
		const hwmonDir = '/sys/class/hwmon';
		if (fs.existsSync(hwmonDir)) {
			const dirs = fs.readdirSync(hwmonDir);
			for (const dir of dirs) {
				const namePath = path.join(hwmonDir, dir, 'name');
				if (fs.existsSync(namePath)) {
					const name = fs.readFileSync(namePath, 'utf8').trim();
					if (name.includes('k10temp') || name.includes('coretemp') || name.includes('cpu')) {
						const tempPath = path.join(hwmonDir, dir, 'temp1_input');
						if (fs.existsSync(tempPath)) {
							const rawTemp = parseInt(fs.readFileSync(tempPath, 'utf8').trim(), 10);
							return parseFloat((rawTemp / 1000.0).toFixed(1));
						}
					}
				}
			}
		}
	} catch (err) {
		// ignore
	}
	return null;
}

// Helper to get raw CPU tick counts
function getCpuUsageSample() {
	const cpus = os.cpus();
	let totalIdle = 0;
	let totalTick = 0;
	for (const cpu of cpus) {
		for (const type in cpu.times) {
			totalTick += cpu.times[type];
		}
		totalIdle += cpu.times.idle;
	}
	return { idle: totalIdle, total: totalTick };
}

// Promise wrapper to calculate CPU usage over a short interval (e.g. 150ms)
function getCpuUsage(intervalMs = 150) {
	return new Promise(resolve => {
		const start = getCpuUsageSample();
		setTimeout(() => {
			const end = getCpuUsageSample();
			const idleDifference = end.idle - start.idle;
			const totalDifference = end.total - start.total;
			const usagePercentage = 100 - (totalDifference === 0 ? 0 : Math.round((100 * idleDifference) / totalDifference));
			resolve(usagePercentage);
		}, intervalMs);
	});
}

// Fetch SSD space allocation and usage
function getSsdUsage() {
	try {
		const stdout = execSync('df -h /').toString();
		const lines = stdout.trim().split('\n');
		if (lines.length >= 2) {
			const parts = lines[1].replace(/\s+/g, ' ').split(' ');
			if (parts.length >= 5) {
				return {
					total_gb: parts[1],
					used_gb: parts[2],
					free_gb: parts[3],
					use_percentage: parseInt(parts[4].replace('%', ''), 10),
					mount_point: parts[5]
				};
			}
		}
	} catch (err) {
		// ignore
	}
	return {
		total_gb: 'N/A',
		used_gb: 'N/A',
		free_gb: 'N/A',
		use_percentage: 0,
		mount_point: '/'
	};
}

// Fetch stats of each GPU via nvidia-smi
function getGpuStats() {
	try {
		const output = execSync('nvidia-smi --query-gpu=index,name,utilization.gpu,temperature.gpu,memory.total,memory.used --format=csv,noheader,nounits').toString();
		const lines = output.trim().split('\n');
		return lines
			.map(line => {
				const parts = line.split(',').map(part => part.trim());
				if (parts.length >= 6) {
					return {
						index: parseInt(parts[0], 10),
						name: parts[1],
						utilization: parseInt(parts[2], 10),
						temperature: parseInt(parts[3], 10),
						memory_total: parseInt(parts[4], 10),
						memory_used: parseInt(parts[5], 10)
					};
				}
				return null;
			})
			.filter(Boolean);
	} catch (err) {
		return [];
	}
}

// Check active state of systemd service
function getVllmServiceStatus() {
	try {
		const stdout = execSync('systemctl is-active vllm.service').toString().trim();
		return stdout; // active, inactive, failed, activating, etc.
	} catch (err) {
		return 'inactive';
	}
}

// Parse active vLLM command line arguments from running processes on a specific port
function getVllmParametersForPort(port, serviceDefaultParams = {}) {
	let commandLine = '';
	try {
		const stdout = execSync('ps aux | grep -i vllm.entrypoints.openai.api_server | grep -v grep').toString();
		const lines = stdout.trim().split('\n');
		// Find the line matching the specific port
		const portPattern = new RegExp(`--port\\s+["']?${port}["']?(?:\\s|$)`);
		const line = lines.find(l => portPattern.test(l));
		if (line) {
			commandLine = line;
		}
	} catch (err) {
		// ignore
	}

	const params = {
		model: serviceDefaultParams.model || 'Unknown',
		tensor_parallel_size: serviceDefaultParams.tensor_parallel_size || 'Unknown',
		max_model_len: serviceDefaultParams.max_model_len || 'Unknown',
		kv_cache_dtype: serviceDefaultParams.kv_cache_dtype || 'Unknown',
		gpu_memory_utilization: serviceDefaultParams.gpu_memory_utilization || 'Unknown',
		enforce_eager: serviceDefaultParams.enforce_eager ? 'Enabled' : 'Disabled',
		port: String(port),
		host: serviceDefaultParams.host || '0.0.0.0',
		enable_prefix_caching: serviceDefaultParams.enable_prefix_caching ? 'Enabled' : 'Disabled'
	};

	if (commandLine) {
		const modelMatch = commandLine.match(/--model\s+["']?([^\s"'\\]+)["']?/);
		const tpMatch = commandLine.match(/--tensor-parallel-size\s+(\d+)/);
		const maxLenMatch = commandLine.match(/--max-model-len\s+(\d+)/);
		const kvMatch = commandLine.match(/--kv-cache-dtype\s+([^\s"'\\]+)/);
		const gpuMemMatch = commandLine.match(/--gpu-memory-utilization\s+([\d\.]+)/);
		const hostMatch = commandLine.match(/--host\s+([^\s"'\\]+)/);

		if (modelMatch) params.model = modelMatch[1];
		if (tpMatch) params.tensor_parallel_size = tpMatch[1];
		if (maxLenMatch) params.max_model_len = maxLenMatch[1];
		if (kvMatch) params.kv_cache_dtype = kvMatch[1];
		if (gpuMemMatch) params.gpu_memory_utilization = gpuMemMatch[1];
		if (hostMatch) params.host = hostMatch[1];

		params.enforce_eager = commandLine.includes('--enforce-eager') ? 'Enabled' : 'Disabled';
		params.enable_prefix_caching = commandLine.includes('--enable-prefix-caching') ? 'Enabled' : 'Disabled';
	}

	return params;
}

// Scrape and parse Prometheus metrics for a specific port
async function getVllmMetrics(port) {
	const defaultMetrics = {
		status: 'offline',
		gpu_cache_usage_percentage: 0,
		cpu_cache_usage_percentage: 0,
		max_context_tokens_gpu: 32768,
		current_context_tokens_total: 0,
		prompt_tokens_total: 0,
		generation_tokens_total: 0
	};

	try {
		const controller = new AbortController();
		const timeoutId = setTimeout(() => controller.abort(), 1200); // 1.2s timeout
		const response = await fetch(`http://127.0.0.1:${port}/metrics`, {
			signal: controller.signal
		});
		clearTimeout(timeoutId);

		if (!response.ok) {
			return defaultMetrics;
		}
		const metricsText = await response.text();

		const lineRegex = /^vllm:cache_config_info(\{[^\}]*\})?\s+([\d\.]+)/m;
		const match = metricsText.match(lineRegex);
		let configLabels = {};
		if (match && match[1]) {
			const labelsText = match[1];
			const labelRegex = /([a-zA-Z0-9_-]+)="([^"]*)"/g;
			let labelMatch;
			while ((labelMatch = labelRegex.exec(labelsText)) !== null) {
				configLabels[labelMatch[1]] = labelMatch[2];
			}
		}

		function parseMetricValue(metricName) {
			const regex = new RegExp(`^${metricName}(?:\\{[^\\}]*\\})?\\s+([\\d\\.e\\+-]+)`, 'm');
			const metricMatch = metricsText.match(regex);
			if (metricMatch) {
				return parseFloat(metricMatch[1]);
			}
			return 0;
		}

		const kv_cache_size_tokens = parseInt(configLabels.kv_cache_size_tokens || '90112', 10);

		const gpu_cache_usage_perc = parseMetricValue('vllm:kv_cache_usage_perc') * 100;
		const cpu_cache_usage_perc = parseMetricValue('vllm:cpu_cache_usage_perc') * 100;

		const current_context_tokens_total = Math.round(kv_cache_size_tokens * (gpu_cache_usage_perc / 100));

		const prompt_tokens_total = parseMetricValue('vllm:prompt_tokens_total');
		const generation_tokens_total = parseMetricValue('vllm:generation_tokens_total');

		return {
			status: 'online',
			gpu_cache_usage_percentage: Math.round(gpu_cache_usage_perc),
			cpu_cache_usage_percentage: Math.round(cpu_cache_usage_perc),
			max_context_tokens_gpu: kv_cache_size_tokens,
			current_context_tokens_total: current_context_tokens_total,
			prompt_tokens_total: Math.round(prompt_tokens_total),
			generation_tokens_total: Math.round(generation_tokens_total)
		};
	} catch (err) {
		return defaultMetrics;
	}
}

// Retrieve loaded model name from /v1/models endpoint
function getLoadedModelName(port) {
	return new Promise(resolve => {
		const req = http.get(
			{
				host: '127.0.0.1',
				port: port,
				path: '/v1/models',
				headers: {
					Authorization: 'Bearer sk-qwen-dual-gpu-secure-2026'
				},
				timeout: 1500
			},
			res => {
				let data = '';
				res.on('data', chunk => {
					data += chunk;
				});
				res.on('end', () => {
					try {
						const parsed = JSON.parse(data);
						if (parsed && parsed.data && parsed.data.length > 0) {
							resolve(parsed.data[0].id);
							return;
						}
					} catch (e) {
						// ignore
					}
					resolve('Qwen/Qwen3-14B-Instruct-AWQ');
				});
			}
		);
		req.on('error', () => resolve('Qwen/Qwen3-14B-Instruct-AWQ'));
		req.on('timeout', () => {
			req.destroy();
			resolve('Qwen/Qwen3-14B-Instruct-AWQ');
		});
	});
}

// Get service type (text or image) by port from configurations
function getServiceTypeByPort(port) {
	try {
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');

		let configs = [];
		if (fs.existsSync(configsPath)) {
			configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
		}

		let selectedConfigName = '';
		if (fs.existsSync(activePath)) {
			const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
			if (activeData && activeData.name) {
				selectedConfigName = activeData.name;
			}
		}

		const selectedConfigObj = configs.find(c => c.name === selectedConfigName) || configs[0];

		if (selectedConfigObj && selectedConfigObj.services) {
			const activeService = selectedConfigObj.services.find(s => s.vllm_arguments && s.vllm_arguments.port === port);
			if (activeService && activeService.type) {
				return activeService.type;
			}
		}

		// Fallback: search all configs if active config doesn't have it
		for (const config of configs) {
			if (config.services) {
				const found = config.services.find(s => s.vllm_arguments && s.vllm_arguments.port === port);
				if (found && found.type) {
					return found.type;
				}
			}
		}
	} catch (err) {
		// Ignore error, fallback to 'text'
	}
	return 'text';
}

// Benchmark speed test helper
function runSpeedTest(port) {
	return new Promise(async (resolve, reject) => {
		try {
			const model = await getLoadedModelName(port);
			const serviceType = getServiceTypeByPort(port);

			// If this is an image generation service
			if (serviceType === 'image') {
				try {
					const imgStartTime = Date.now();
					const response = await fetch(`http://127.0.0.1:${port}/v1/images/generations`, {
						method: 'POST',
						headers: {
							'Content-Type': 'application/json',
							Authorization: 'Bearer sk-qwen-dual-gpu-secure-2026'
						},
						body: JSON.stringify({
							prompt: 'A border collie running in a plain with sheep.',
							num_inference_steps: 4,
							size: '1024x1024'
						})
					});

					if (!response.ok) {
						reject(new Error('Image Generation HTTP status ' + response.status));
						return;
					}

					await response.json();
					const durationMs = Date.now() - imgStartTime;
					const stepsPerSec = 4 / (durationMs / 1000);

					resolve({
						ttft_ms: durationMs,
						tokens_per_second: parseFloat(stepsPerSec.toFixed(2)),
						tokens_generated: 4,
						generation_time_s: parseFloat((durationMs / 1000).toFixed(2))
					});
					return;
				} catch (imgErr) {
					reject(imgErr);
					return;
				}
			}

			const runSingleTextStream = (maxTokens, isWarmup = false) => {
				return new Promise((resolve, reject) => {
					const startTime = Date.now();
					let firstTokenTime = null;
					let tokenCount = 0;
					let finalUsageTokens = null;

					const payload = JSON.stringify({
						model: model,
						messages: [
							{
								role: 'user',
								content: 'Write a detailed explanation of GPU acceleration and AI inference optimization.'
							}
						],
						max_tokens: maxTokens,
						stream: true,
						stream_options: { include_usage: true }
					});

					const options = {
						hostname: '127.0.0.1',
						port: port,
						path: '/v1/chat/completions',
						method: 'POST',
						headers: {
							'Content-Type': 'application/json',
							Authorization: 'Bearer sk-qwen-dual-gpu-secure-2026',
							'Content-Length': Buffer.byteLength(payload)
						},
						timeout: isWarmup ? 10000 : 20000
					};

					const req = http.request(options, res => {
						if (res.statusCode !== 200) {
							reject(new Error('HTTP status ' + res.statusCode));
							return;
						}

						let buffer = '';
						res.on('data', chunk => {
							buffer += chunk.toString();
							const lines = buffer.split('\n');
							buffer = lines.pop(); // Keep incomplete line in buffer

							for (const line of lines) {
								const trimmed = line.trim();
								if (trimmed.startsWith('data: ') && !trimmed.includes('[DONE]')) {
									try {
										const jsonStr = trimmed.substring(6).trim();
										const parsed = JSON.parse(jsonStr);

										if (parsed.usage && typeof parsed.usage.completion_tokens === 'number') {
											finalUsageTokens = parsed.usage.completion_tokens;
										}

										if (parsed.choices && parsed.choices[0] && parsed.choices[0].delta) {
											const delta = parsed.choices[0].delta;
											const text = delta.content || delta.reasoning || delta.reasoning_content || '';
											if (text.length > 0) {
												if (!firstTokenTime) {
													firstTokenTime = Date.now();
												}
												tokenCount++;
											}
										}
									} catch (e) {
										// ignore parse errors
									}
								}
							}
						});

						res.on('end', () => {
							if (buffer) {
								const trimmed = buffer.trim();
								if (trimmed.startsWith('data: ') && !trimmed.includes('[DONE]')) {
									try {
										const jsonStr = trimmed.substring(6).trim();
										const parsed = JSON.parse(jsonStr);

										if (parsed.usage && typeof parsed.usage.completion_tokens === 'number') {
											finalUsageTokens = parsed.usage.completion_tokens;
										}

										if (parsed.choices && parsed.choices[0] && parsed.choices[0].delta) {
											const delta = parsed.choices[0].delta;
											const text = delta.content || delta.reasoning || delta.reasoning_content || '';
											if (text.length > 0) {
												if (!firstTokenTime) {
													firstTokenTime = Date.now();
												}
												tokenCount++;
											}
										}
									} catch (e) {
										// ignore parse errors
									}
								}
							}

							const endTime = Date.now();
							const ttft = firstTokenTime ? firstTokenTime - startTime : endTime - startTime;
							const totalGenTime = firstTokenTime ? endTime - firstTokenTime : endTime - startTime;
							const actualTokens = finalUsageTokens !== null ? finalUsageTokens : tokenCount;
							const tokPerSec = totalGenTime > 0 && actualTokens > 0 ? parseFloat((actualTokens / (totalGenTime / 1000)).toFixed(2)) : 0;

							resolve({
								ttft_ms: ttft,
								tokens_per_second: tokPerSec,
								tokens_generated: actualTokens,
								generation_time_s: parseFloat((totalGenTime / 1000).toFixed(2))
							});
						});
					});

					req.on('error', err => reject(err));
					req.on('timeout', () => {
						req.destroy();
						reject(new Error('Timeout waiting for response from vLLM on port ' + port));
					});

					req.write(payload);
					req.end();
				});
			};

			// Execute a quick warmup (5 tokens) followed by the main benchmark (100 tokens)
			try {
				await runSingleTextStream(5, true);
			} catch (e) {
				// Warmup error can be safely ignored
			}

			const mainStats = await runSingleTextStream(100, false);
			resolve(mainStats);
		} catch (err) {
			reject(err);
		}
	});
}

let speedTracker = { lastBytes: 0, lastTime: Date.now(), speedStr: '0 MB/s' };

function getModelCacheInfo(modelName) {
	if (!modelName) return { downloaded: false, size_bytes: 0, size_gb: '0.00' };
	const folderName = 'models--' + modelName.replace(/\//g, '--');
	const homeDir = process.env.HOME || '/home/nicolas';
	const modelCacheDir = path.join(homeDir, '.cache', 'huggingface', 'hub', folderName);

	if (!fs.existsSync(modelCacheDir)) {
		return { downloaded: false, size_bytes: 0, size_gb: '0.00' };
	}

	let totalBytes = 0;
	const blobsDir = path.join(modelCacheDir, 'blobs');
	const targetDir = fs.existsSync(blobsDir) ? blobsDir : modelCacheDir;

	try {
		const files = fs.readdirSync(targetDir);
		for (const f of files) {
			const fp = path.join(targetDir, f);
			try {
				const stat = fs.statSync(fp);
				if (stat.isFile()) totalBytes += stat.size;
			} catch (e) {}
		}
	} catch (e) {}

	const downloaded = totalBytes > 500 * 1024 * 1024;
	const size_gb = (totalBytes / (1024 * 1024 * 1024)).toFixed(1);
	return { downloaded, size_bytes: totalBytes, size_gb, path: modelCacheDir };
}

function getDownloadProgress(isFullyOnline) {
	try {
		if (isFullyOnline) {
			return {
				active: false,
				percent: 100,
				stage: 'Ready',
				detail: 'Model loaded and online'
			};
		}

		const vllmServiceStatus = getVllmServiceStatus();
		if (vllmServiceStatus !== 'active' && vllmServiceStatus !== 'activating') {
			return { active: false };
		}

		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		let activeName = 'Qwen 3 32B AWQ Dual GPU';
		if (fs.existsSync(activePath)) {
			try {
				const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
				if (activeData && (activeData.name || activeData.selected)) {
					activeName = activeData.selected || activeData.name;
				}
			} catch (e) {}
		}

		let configs = [];
		if (fs.existsSync(configsPath)) {
			try {
				configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
			} catch (e) {}
		}

		const config = configs.find(c => c.name === activeName) || configs[0];
		if (!config || !config.services || !config.services[0]) {
			return { active: false };
		}

		const model = config.services[0].vllm_arguments ? config.services[0].vllm_arguments.model : null;
		if (!model) return { active: false };

		const folderName = 'models--' + model.replace(/\//g, '--');
		const homeDir = process.env.HOME || '/home/nicolas';
		const modelCacheDir = path.join(homeDir, '.cache', 'huggingface', 'hub', folderName);

		if (!fs.existsSync(modelCacheDir)) {
			return {
				active: true,
				percent: 0,
				downloaded_gb: '0.00',
				total_gb: 'Unknown',
				speed: '0 MB/s',
				stage: 'Connecting to Hugging Face Hub...',
				detail: `Preparing to download ${model}`,
				model
			};
		}

		const blobsDir = path.join(modelCacheDir, 'blobs');
		let totalDownloadedBytes = 0;
		if (fs.existsSync(blobsDir)) {
			const files = fs.readdirSync(blobsDir);
			files.forEach(f => {
				try {
					const stat = fs.statSync(path.join(blobsDir, f));
					totalDownloadedBytes += stat.size;
				} catch (e) {}
			});
		}

		let totalExpectedSize = 0;
		const snapshotsDir = path.join(modelCacheDir, 'snapshots');
		if (fs.existsSync(snapshotsDir)) {
			const snaps = fs.readdirSync(snapshotsDir);
			if (snaps.length > 0) {
				const indexPath = path.join(snapshotsDir, snaps[0], 'model.safetensors.index.json');
				if (fs.existsSync(indexPath)) {
					try {
						const indexContent = JSON.parse(fs.readFileSync(indexPath, 'utf8'));
						if (indexContent.metadata && indexContent.metadata.total_size) {
							totalExpectedSize = indexContent.metadata.total_size;
						}
					} catch (e) {}
				}
			}
		}

		if (!totalExpectedSize && totalDownloadedBytes > 0) {
			totalExpectedSize = Math.max(totalDownloadedBytes, 19338405888);
		}

		const now = Date.now();
		const timeDiff = (now - speedTracker.lastTime) / 1000;
		if (timeDiff >= 1) {
			if (speedTracker.lastBytes > 0 && totalDownloadedBytes > speedTracker.lastBytes) {
				const bytesDiff = totalDownloadedBytes - speedTracker.lastBytes;
				const bps = bytesDiff / timeDiff;
				if (bps >= 1073741824) {
					speedTracker.speedStr = `${(bps / 1073741824).toFixed(1)} GB/s`;
				} else if (bps >= 1048576) {
					speedTracker.speedStr = `${(bps / 1048576).toFixed(1)} MB/s`;
				} else if (bps >= 1024) {
					speedTracker.speedStr = `${(bps / 1024).toFixed(1)} KB/s`;
				} else {
					speedTracker.speedStr = `${bps.toFixed(0)} B/s`;
				}
			} else if (speedTracker.lastBytes > 0 && totalDownloadedBytes === speedTracker.lastBytes) {
				speedTracker.speedStr = '0 MB/s';
			}
			speedTracker.lastBytes = totalDownloadedBytes;
			speedTracker.lastTime = now;
		}

		const downloadedGB = (totalDownloadedBytes / (1024 * 1024 * 1024)).toFixed(1);
		const totalGB = totalExpectedSize > 0 ? (totalExpectedSize / (1024 * 1024 * 1024)).toFixed(1) : 'N/A';

		const isDownloading = totalExpectedSize > 0 && totalDownloadedBytes < totalExpectedSize - 100 * 1024 * 1024;
		if (!isDownloading) {
			return { active: false };
		}

		let percent = totalExpectedSize > 0 ? Math.min(99, Math.round((totalDownloadedBytes / totalExpectedSize) * 100)) : 0;
		let stage = 'Downloading Model Weights';
		const shortModel = model.split('/').pop() || model;

		return {
			active: true,
			percent,
			downloaded_gb: downloadedGB,
			total_gb: totalGB,
			speed: speedTracker.speedStr,
			stage,
			detail: `${shortModel} (${downloadedGB} / ${totalGB} GB)`,
			model
		};
	} catch (err) {
		return { active: false, error: err.message };
	}
}

// JSON API Endpoint: Stats retrieval for system and config services
app.get('/stats', async (req, res) => {
	try {
		const cpuUsage = await getCpuUsage(150);
		const cpuTemp = getCpuTemperature();
		const systemGpus = getGpuStats();
		const ssd = getSsdUsage();
		const serviceStatus = getVllmServiceStatus();

		let selectedConfigName = 'Single 27B Coder Qwen 3.8';
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');

		let configs = [];
		if (fs.existsSync(configsPath)) {
			try {
				configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
			} catch (e) {
				// ignore
			}
		}

		if (fs.existsSync(activePath)) {
			try {
				const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
				if (activeData && activeData.name) {
					selectedConfigName = activeData.name;
				}
			} catch (e) {
				// ignore
			}
		}

		const selectedConfigObj = configs.find(c => c.name === selectedConfigName) || configs[0];

		const services = [];
		if (selectedConfigObj && selectedConfigObj.services) {
			for (const service of selectedConfigObj.services) {
				const port = service.vllm_arguments.port || 8001;
				const cudaVisible = service.environment_variables.CUDA_VISIBLE_DEVICES || '0,1';

				// Fetch process parameters and prometheus stats
				const parameters = getVllmParametersForPort(port, service.vllm_arguments);
				const metrics = await getVllmMetrics(port);

				services.push({
					name: service.vllm_arguments.model || 'vLLM Model',
					port: port,
					type: service.type || 'text',
					description: selectedConfigObj.description,
					cuda_visible_devices: cudaVisible,
					vllm_arguments: service.vllm_arguments,
					environment_variables: service.environment_variables,
					metrics: metrics,
					parameters: parameters
				});
			}
		}

		const isFullyOnline = services.length > 0 && services.some(s => s.metrics && s.metrics.status === 'online');
		const downloadProgress = getDownloadProgress(isFullyOnline);

		res.json({
			service_status: serviceStatus,
			selected_config: selectedConfigName,
			configs: configs.map(c => {
				const model = c.services?.[0]?.vllm_arguments?.model || '';
				const cacheInfo = getModelCacheInfo(model);
				return {
					name: c.name,
					description: c.description,
					model: model,
					weights_downloaded: cacheInfo.downloaded,
					weights_size_gb: cacheInfo.size_gb
				};
			}),
			cpu: {
				usage_percentage: cpuUsage,
				temperature_celsius: cpuTemp
			},
			gpus: systemGpus,
			ssd: ssd,
			services: services,
			download_progress: downloadProgress
		});
	} catch (err) {
		res.status(500).json({ error: 'Failed to retrieve stats', message: err.message });
	}
});

// Controls API Endpoints
app.post('/api/vllm/start', (req, res) => {
	try {
		execSync('sudo systemctl start vllm.service');
		res.json({ success: true, message: 'vLLM start signal sent successfully' });
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

app.post('/api/vllm/stop', (req, res) => {
	try {
		execSync('sudo systemctl stop vllm.service');
		res.json({ success: true, message: 'vLLM stop signal sent successfully' });
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

app.post('/api/vllm/restart', (req, res) => {
	try {
		execSync('sudo systemctl restart vllm.service');
		res.json({
			success: true,
			message: 'vLLM restart signal sent successfully'
		});
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Retrieve systemd journalctl daemon logs
app.get('/api/vllm/logs', (req, res) => {
	try {
		const linesVal = parseInt(req.query.lines, 10);
		const lines = !isNaN(linesVal) && linesVal > 0 && linesVal <= 1000 ? linesVal : 100;

		exec(`journalctl -u vllm.service -n ${lines} --no-pager`, (err, stdout, stderr) => {
			if (err) {
				return res.status(500).json({ success: false, error: err.message, stderr });
			}
			res.json({ success: true, logs: stdout });
		});
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Run speed test sequentially across running services or specifically for a single port
app.post('/api/vllm/test-speed', async (req, res) => {
	try {
		const reqPort = req.body.port;
		if (reqPort) {
			const port = parseInt(reqPort, 10);
			const stats = await runSpeedTest(port);
			return res.json({
				success: true,
				results: [
					{
						port: port,
						model: await getLoadedModelName(port),
						type: getServiceTypeByPort(port),
						stats: stats
					}
				]
			});
		}

		// Default: sequential speed benchmark across all running services in active config
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');

		let configs = [];
		if (fs.existsSync(configsPath)) {
			configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
		}

		let selectedName = 'Single 27B Coder Qwen 3.8';
		if (fs.existsSync(activePath)) {
			try {
				const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
				if (activeData && activeData.name) {
					selectedName = activeData.name;
				}
			} catch (e) {
				// ignore
			}
		}

		const config = configs.find(c => c.name === selectedName) || configs[0];
		const results = [];

		if (config && config.services) {
			for (const service of config.services) {
				const port = service.vllm_arguments.port || 8000;
				try {
					const stats = await runSpeedTest(port);
					results.push({
						port: port,
						model: service.vllm_arguments.model,
						type: service.type || 'text',
						stats: stats
					});
				} catch (err) {
					results.push({
						port: port,
						model: service.vllm_arguments.model,
						type: service.type || 'text',
						error: err.message
					});
				}
			}
		}

		res.json({ success: true, results });
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Configs API Endpoints
app.get('/api/configs', (req, res) => {
	try {
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');

		if (!fs.existsSync(configsPath)) {
			return res.status(404).json({ success: false, error: 'configs.json not found' });
		}

		const configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
		let selected = configs[0]?.name || '';

		if (fs.existsSync(activePath)) {
			try {
				const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
				if (activeData && activeData.name) {
					selected = activeData.name;
				}
			} catch (e) {
				// ignore
			}
		}

		res.json({
			success: true,
			configs: configs.map(c => ({
				name: c.name,
				description: c.description
			})),
			selected
		});
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

app.post('/api/configs/select', (req, res) => {
	try {
		const { name } = req.body;
		if (!name) {
			return res.status(400).json({ success: false, error: 'Missing configuration name' });
		}

		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
		const exists = configs.some(c => c.name === name);

		if (!exists) {
			return res.status(400).json({ success: false, error: 'Configuration name does not exist' });
		}

		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');
		fs.writeFileSync(activePath, JSON.stringify({ name }, null, 2));

		res.json({ success: true, message: `Configuration changed to ${name}` });
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

app.post('/api/configs/delete-weights', (req, res) => {
	try {
		const { configName, model } = req.body;
		const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
		const configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
		let targetModel = model;

		if (!targetModel && configName) {
			const config = configs.find(c => c.name === configName);
			if (config && config.services && config.services[0]) {
				targetModel = config.services[0].vllm_arguments ? config.services[0].vllm_arguments.model : null;
			}
		}

		if (!targetModel) {
			return res.status(400).json({ success: false, error: 'Could not identify model to delete' });
		}

		// Verify vLLM service is not running if targetModel matches active model
		const serviceStatus = getVllmServiceStatus();
		const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');
		let activeName = '';
		try {
			activeName = JSON.parse(fs.readFileSync(activePath, 'utf8')).name;
		} catch (e) {}

		const activeConfigObj = configs.find(c => c.name === activeName);
		const activeModel = activeConfigObj?.services?.[0]?.vllm_arguments?.model;

		if (targetModel === activeModel && (serviceStatus === 'active' || serviceStatus === 'activating')) {
			return res.status(400).json({ success: false, error: 'Cannot delete model weights while vLLM server is running for this model' });
		}

		const cacheInfo = getModelCacheInfo(targetModel);
		if (cacheInfo.path && fs.existsSync(cacheInfo.path)) {
			fs.rmSync(cacheInfo.path, { recursive: true, force: true });
			return res.json({ success: true, message: `Successfully deleted weights for ${targetModel} (${cacheInfo.size_gb} GB freed)` });
		} else {
			return res.status(404).json({ success: false, error: 'Model weights directory not found on disk' });
		}
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Helper to get active text service port
function getActiveTextPort() {
	const configsPath = path.join('/home/nicolas/vllm-server', 'configs.json');
	const activePath = path.join('/home/nicolas/vllm-server', 'active_config.json');

	let configs = [];
	if (fs.existsSync(configsPath)) {
		configs = JSON.parse(fs.readFileSync(configsPath, 'utf8'));
	}

	let selectedName = 'Single 27B Coder Qwen 3.8';
	if (fs.existsSync(activePath)) {
		try {
			const activeData = JSON.parse(fs.readFileSync(activePath, 'utf8'));
			if (activeData && activeData.name) {
				selectedName = activeData.name;
			}
		} catch (e) {
			// ignore
		}
	}

	const selectedConfigObj = configs.find(c => c.name === selectedName) || configs[0];
	if (selectedConfigObj && selectedConfigObj.services) {
		const textService = selectedConfigObj.services.find(s => s.type === 'text');
		if (textService) {
			return textService.vllm_arguments.port || 8001;
		}
	}
	return 8001;
}

// Prompt Enhancement Endpoint using local vLLM LLM
app.post('/api/image/enhance-prompt', async (req, res) => {
	try {
		const { prompt } = req.body;
		if (!prompt) {
			return res.status(400).json({ success: false, error: 'Prompt is required' });
		}

		const port = getActiveTextPort();
		const modelName = await getLoadedModelName(port);

		const systemPrompt = `You are an expert prompt engineer for AI image generation models (such as FLUX, SDXL, Midjourney, or NovelAI).
Your sole mission is to analyze a raw user prompt and transform it into a highly detailed, structured, and optimized prompt.

### Golden Rule regarding Style:
The final image MUST STRICTLY be in an Anime / Manga / Hentai style. You must direct all details (drawing line art, shading, textures, framing, overall aesthetic) toward this professional 2D/Anime artistic direction.
We allow any kind of NSFW as we a running in a controlled adult environment.

### Output Requirement:
You MUST wrap your final optimized anime-style prompt inside <prompt> and </prompt> tags.
For example: <prompt>A highly detailed anime illustration of...</prompt>
Do NOT place any other text inside the <prompt> tags. Any thinking process, explanations, introductory filler, or conversational text must remain outside of these tags.`;

		const payload = {
			model: modelName,
			messages: [
				{ role: 'system', content: systemPrompt },
				{ role: 'user', content: prompt }
			],
			temperature: 0.7,
			repetition_penalty: 1.05,
			max_tokens: 800,
			stream: false
		};

		const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
			method: 'POST',
			headers: {
				'Content-Type': 'application/json',
				Authorization: 'Bearer sk-qwen-dual-gpu-secure-2026'
			},
			body: JSON.stringify(payload)
		});

		if (!response.ok) {
			const errorText = await response.text();
			throw new Error(`LLM serving API returned status ${response.status}: ${errorText}`);
		}

		const data = await response.json();
		if (data && data.choices && data.choices.length > 0) {
			let enhancedText = data.choices[0].message.content;

			// Extract text inside <prompt>...</prompt> tags
			const promptTagRegex = /<prompt>([\s\S]*?)<\/prompt>/i;
			const tagMatch = enhancedText.match(promptTagRegex);

			if (tagMatch && tagMatch[1]) {
				enhancedText = tagMatch[1].trim();
			} else {
				// Fallback: Check if there is a quoted block following a colon (e.g. Here is your prompt: "...")
				const quoteRegex = /(?:^|\n)[^"\n]*?:\s*"([^"]+)"/i;
				const quoteMatch = enhancedText.match(quoteRegex);
				if (quoteMatch && quoteMatch[1]) {
					enhancedText = quoteMatch[1].trim();
				} else {
					// Manual fallback cleaning
					enhancedText = enhancedText.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
					enhancedText = enhancedText.replace(/<think>[\s\S]*/gi, '').trim();
					enhancedText = enhancedText.replace(/<\/think>/gi, '').trim();

					// Clean up any other conversational filler or markdown headers
					enhancedText = enhancedText.replace(/^\*\*?Optimized Prompt\*\*?:?\s*/i, '').trim();
					enhancedText = enhancedText
						.replace(
							/^(Sure, here is the optimized prompt:|Here is the highly detailed anime-style prompt:|Here is your optimized prompt:|Here is the optimized prompt based on your input:|Here is the enhanced prompt:|Here is a highly optimized prompt for generating[^:]*:)\s*/i,
							''
						)
						.trim();

					// Remove leading/trailing quotes or backticks if wrapped
					if (enhancedText.startsWith('"') && enhancedText.endsWith('"')) {
						enhancedText = enhancedText.slice(1, -1).trim();
					}
					if (enhancedText.startsWith('`') && enhancedText.endsWith('`')) {
						enhancedText = enhancedText.slice(1, -1).trim();
					}
				}
			}

			res.json({ success: true, enhancedText });
		} else {
			throw new Error('Invalid response structure from LLM serving API');
		}
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Image Generation Proxy Endpoint
app.post('/api/image/generate', async (req, res) => {
	try {
		const { port, prompt, negative_prompt, num_inference_steps, guidance_scale, size, reference_urls } = req.body;
		if (!port) {
			return res.status(400).json({ success: false, error: 'Port is required' });
		}
		if (!prompt) {
			return res.status(400).json({ success: false, error: 'Prompt is required' });
		}

		const response = await fetch(`http://127.0.0.1:${port}/v1/images/generations`, {
			method: 'POST',
			headers: {
				'Content-Type': 'application/json',
				Authorization: 'Bearer sk-qwen-dual-gpu-secure-2026'
			},
			body: JSON.stringify({
				prompt,
				negative_prompt: negative_prompt || undefined,
				num_inference_steps: num_inference_steps ? parseInt(num_inference_steps) : 30,
				guidance_scale: guidance_scale ? parseFloat(guidance_scale) : 7.5,
				size: size || '1024x1024',
				response_format: 'url',
				reference_urls: reference_urls || undefined
			})
		});

		if (!response.ok) {
			const text = await response.text();
			return res.status(response.status).json({ success: false, error: text || 'Error from image generator' });
		}

		const data = await response.json();
		res.json({ success: true, data });
	} catch (err) {
		res.status(500).json({ success: false, error: err.message });
	}
});

// Fallback: serve index.html for unknown routes
app.get('*', (req, res) => {
	res.sendFile(path.resolve('web_view/index.html'));
});

// App listening
app.listen(PORT, '0.0.0.0', () => {
	console.log(`Express dashboard server running on http://0.0.0.0:${PORT}`);
});
