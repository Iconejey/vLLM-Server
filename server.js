import express from "express";
import os from "os";
import { exec, execSync } from "child_process";
import fs from "fs";
import path from "path";

const app = express();
const PORT = 8001;

// Function to get active vLLM process command line to parse max-model-len dynamically
function getMaxModelLen() {
  try {
    const stdout = execSync(
      "ps aux | grep -i vllm.entrypoints.openai.api_server | grep -v grep",
    ).toString();
    const match = stdout.match(/--max-model-len\s+(\d+)/);
    if (match) {
      return parseInt(match[1], 10);
    }
  } catch (err) {
    // ignore error, will fallback
  }
  return 65536; // Fallback default
}

// Function to find AMD/Intel CPU temperature
function getCpuTemperature() {
  try {
    const hwmonDir = "/sys/class/hwmon";
    if (fs.existsSync(hwmonDir)) {
      const dirs = fs.readdirSync(hwmonDir);
      for (const dir of dirs) {
        const namePath = path.join(hwmonDir, dir, "name");
        if (fs.existsSync(namePath)) {
          const name = fs.readFileSync(namePath, "utf8").trim();
          if (
            name.includes("k10temp") ||
            name.includes("coretemp") ||
            name.includes("cpu")
          ) {
            const tempPath = path.join(hwmonDir, dir, "temp1_input");
            if (fs.existsSync(tempPath)) {
              const rawTemp = parseInt(
                fs.readFileSync(tempPath, "utf8").trim(),
                10,
              );
              return parseFloat((rawTemp / 1000.0).toFixed(1));
            }
          }
        }
      }
    }
  } catch (err) {
    // ignore, return null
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

// Promise wrapper to calculate CPU usage over a short interval (e.g. 200ms)
function getCpuUsage(intervalMs = 200) {
  return new Promise((resolve) => {
    const start = getCpuUsageSample();
    setTimeout(() => {
      const end = getCpuUsageSample();
      const idleDifference = end.idle - start.idle;
      const totalDifference = end.total - start.total;
      const usagePercentage =
        100 -
        (totalDifference === 0
          ? 0
          : Math.round((100 * idleDifference) / totalDifference));
      resolve(usagePercentage);
    }, intervalMs);
  });
}

// Fetch SSD storage usage
function getSsdUsage() {
  try {
    const stdout = execSync("df -h /").toString().trim();
    const lines = stdout.split("\n");
    if (lines.length >= 2) {
      const parts = lines[1].replace(/\s+/g, " ").split(" ");
      if (parts.length >= 5) {
        return {
          total_gb: parts[1],
          used_gb: parts[2],
          free_gb: parts[3],
          use_percentage: parseInt(parts[4].replace("%", ""), 10),
          mount_point: parts[5],
        };
      }
    }
  } catch (err) {
    // ignore
  }
  return {
    total_gb: "N/A",
    used_gb: "N/A",
    free_gb: "N/A",
    use_percentage: 0,
    mount_point: "/",
  };
}

// Fetch stats of each GPU via nvidia-smi
function getGpuStats() {
  try {
    const output = execSync(
      "nvidia-smi --query-gpu=index,name,utilization.gpu,temperature.gpu,memory.total,memory.used --format=csv,noheader,nounits",
    ).toString();
    const lines = output.trim().split("\n");
    return lines
      .map((line) => {
        const parts = line.split(",").map((part) => part.trim());
        if (parts.length >= 6) {
          return {
            index: parseInt(parts[0], 10),
            name: parts[1],
            usage_percentage: parseFloat(parts[2]),
            temperature_celsius: parseFloat(parts[3]),
            memory_total_mb: parseFloat(parts[4]),
            memory_used_mb: parseFloat(parts[5]),
          };
        }
        return null;
      })
      .filter((gpu) => gpu !== null);
  } catch (err) {
    return [];
  }
}

// Query systemd for vLLM service status
function getVllmServiceStatus() {
  try {
    const stdout = execSync("systemctl is-active vllm.service")
      .toString()
      .trim();
    return stdout; // active, inactive, activating, deactivating, failed
  } catch (err) {
    return "inactive";
  }
}

// Parse current model and arguments
function getVllmParameters() {
  let commandLine = "";
  let isRunning = false;
  try {
    const stdout = execSync(
      "ps aux | grep -i vllm.entrypoints.openai.api_server | grep -v grep",
    ).toString();
    if (stdout.trim()) {
      commandLine = stdout;
      isRunning = true;
    }
  } catch (err) {
    // Not running or grep failed
  }

  if (!isRunning) {
    try {
      if (fs.existsSync("/etc/systemd/system/vllm.service")) {
        commandLine = fs.readFileSync(
          "/etc/systemd/system/vllm.service",
          "utf8",
        );
      } else if (fs.existsSync("/home/nicolas/vllm-server/run_server.sh")) {
        commandLine = fs.readFileSync(
          "/home/nicolas/vllm-server/run_server.sh",
          "utf8",
        );
      }
    } catch (e) {
      // ignore
    }
  }

  const params = {
    model: "Unknown",
    tensor_parallel_size: "Unknown",
    max_model_len: "Unknown",
    kv_cache_dtype: "Unknown",
    gpu_memory_utilization: "Unknown",
    enforce_eager: "Disabled",
    port: "8000",
    host: "0.0.0.0",
    enable_prefix_caching: "Disabled",
  };

  if (commandLine) {
    const modelMatch = commandLine.match(/--model\s+["']?([^\s"'\\]+)["']?/);
    const tpMatch = commandLine.match(/--tensor-parallel-size\s+(\d+)/);
    const maxLenMatch = commandLine.match(/--max-model-len\s+(\d+)/);
    const kvMatch = commandLine.match(/--kv-cache-dtype\s+([^\s"'\\]+)/);
    const gpuMemMatch = commandLine.match(
      /--gpu-memory-utilization\s+([\d\.]+)/,
    );
    const portMatch = commandLine.match(/--port\s+(\d+)/);
    const hostMatch = commandLine.match(/--host\s+([^\s"'\\]+)/);

    if (modelMatch) params.model = modelMatch[1];
    if (tpMatch) params.tensor_parallel_size = tpMatch[1];
    if (maxLenMatch) params.max_model_len = maxLenMatch[1];
    if (kvMatch) params.kv_cache_dtype = kvMatch[1];
    if (gpuMemMatch) params.gpu_memory_utilization = gpuMemMatch[1];
    if (portMatch) params.port = portMatch[1];
    if (hostMatch) params.host = hostMatch[1];

    if (commandLine.includes("--enforce-eager")) {
      params.enforce_eager = "Enabled";
    }
    if (commandLine.includes("--enable-prefix-caching")) {
      params.enable_prefix_caching = "Enabled";
    }
  }

  return params;
}

// Helper to scrape & parse the vLLM prometheus metrics
async function getVllmMetrics() {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 1500); // 1.5 second timeout
    const response = await fetch("http://localhost:8000/metrics", {
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      throw new Error(`HTTP error ${response.status}`);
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
      const regex = new RegExp(
        `^${metricName}(?:\\{[^\\}]*\\})?\\s+([\\d\\.e\\+-]+)`,
        "m",
      );
      const metricMatch = metricsText.match(regex);
      if (metricMatch) {
        return parseFloat(metricMatch[1]);
      }
      return 0;
    }

    const kv_cache_size_tokens = parseInt(
      configLabels.kv_cache_size_tokens || "90112",
      10,
    );
    const kv_offloading_size_str = configLabels.kv_offloading_size || "0";
    const kv_offloading_size_gb =
      kv_offloading_size_str === "None" || !kv_offloading_size_str
        ? 0.0
        : parseFloat(kv_offloading_size_str);
    const block_size = parseInt(configLabels.block_size || "1568", 10);

    const gpu_cache_usage_perc = parseMetricValue("vllm:kv_cache_usage_perc");
    const cpu_cache_usage_perc = parseMetricValue(
      "vllm:kv_offload_cpu_cache_usage_perc",
    );

    const kv_offload_store_bytes = parseMetricValue(
      "vllm:kv_offload_store_bytes_total",
    );
    const kv_offload_cpu_alloc_sum = parseMetricValue(
      "vllm:kv_offload_cpu_allocation_size_sum",
    );

    let block_size_bytes = 51331072;
    if (kv_offload_cpu_alloc_sum > 0 && kv_offload_store_bytes > 0) {
      block_size_bytes = kv_offload_store_bytes / kv_offload_cpu_alloc_sum;
    }

    const cpu_cache_capacity_bytes = kv_offloading_size_gb * 1024 * 1024 * 1024;
    const cpu_cache_capacity_blocks =
      cpu_cache_capacity_bytes / block_size_bytes;
    const cpu_cache_capacity_tokens = Math.round(
      cpu_cache_capacity_blocks * block_size,
    );

    const current_gpu_tokens = Math.round(
      gpu_cache_usage_perc * kv_cache_size_tokens,
    );
    const current_cpu_tokens = Math.round(
      cpu_cache_usage_perc * cpu_cache_capacity_tokens,
    );
    const current_total_tokens = current_gpu_tokens + current_cpu_tokens;

    const total_context_usage_percentage = parseFloat(
      ((current_total_tokens / kv_cache_size_tokens) * 100).toFixed(2),
    );

    return {
      status: "online",
      max_context_tokens_gpu: kv_cache_size_tokens,
      current_context_tokens_total: current_total_tokens,
      current_context_tokens_gpu: current_gpu_tokens,
      current_context_tokens_cpu: current_cpu_tokens,
      gpu_cache_usage_percentage: parseFloat(
        (gpu_cache_usage_perc * 100).toFixed(2),
      ),
      cpu_cache_usage_percentage: parseFloat(
        (cpu_cache_usage_perc * 100).toFixed(2),
      ),
      total_context_usage_percentage: total_context_usage_percentage,
      max_model_len: getMaxModelLen(),
      generation_tokens_total: Math.round(
        parseMetricValue("vllm:generation_tokens_total"),
      ),
      prompt_tokens_total: Math.round(
        parseMetricValue("vllm:prompt_tokens_total"),
      ),
    };
  } catch (err) {
    return {
      status: "offline",
      error: err.message,
      max_context_tokens_gpu: 90112,
      current_context_tokens_total: 0,
      current_context_tokens_gpu: 0,
      current_context_tokens_cpu: 0,
      gpu_cache_usage_percentage: 0.0,
      cpu_cache_usage_percentage: 0.0,
      total_context_usage_percentage: 0.0,
      max_model_len: getMaxModelLen(),
      generation_tokens_total: 0,
      prompt_tokens_total: 0,
    };
  }
}

// JSON API Endpoint
app.get("/stats", async (req, res) => {
  try {
    const [cpuUsage, vllmStats] = await Promise.all([
      getCpuUsage(200),
      getVllmMetrics(),
    ]);

    const cpuTemp = getCpuTemperature();
    const gpuStats = getGpuStats();
    const serviceStatus = getVllmServiceStatus();
    const vllmParams = getVllmParameters();

    res.json({
      service_status: serviceStatus,
      vllm: vllmStats,
      parameters: vllmParams,
      cpu: {
        usage_percentage: cpuUsage,
        temperature_celsius: cpuTemp,
      },
      gpus: gpuStats,
      ssd: getSsdUsage(),
    });
  } catch (err) {
    res
      .status(500)
      .json({ error: "Failed to retrieve stats", message: err.message });
  }
});

// Controls API Endpoints
app.post("/api/vllm/start", (req, res) => {
  try {
    execSync("sudo systemctl start vllm.service");
    res.json({ success: true, message: "vLLM start signal sent successfully" });
  } catch (err) {
    res.status(500).json({ success: false, error: err.message });
  }
});

app.post("/api/vllm/stop", (req, res) => {
  try {
    execSync("sudo systemctl stop vllm.service");
    res.json({ success: true, message: "vLLM stop signal sent successfully" });
  } catch (err) {
    res.status(500).json({ success: false, error: err.message });
  }
});

app.post("/api/vllm/restart", (req, res) => {
  try {
    execSync("sudo systemctl restart vllm.service");
    res.json({
      success: true,
      message: "vLLM restart signal sent successfully",
    });
  } catch (err) {
    res.status(500).json({ success: false, error: err.message });
  }
});

// Serve frontend UI on "/"
app.get("/", (req, res) => {
  res.send(`
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="theme-color" content="#191919">
  <title>vLLM Server Manager & Monitor</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background-color: #191919;
      color: #c6c6c6;
      margin: 0;
      padding: 24px;
    }
    .container {
      max-width: 1200px;
      margin: 0 auto;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 2px solid #242424;
      padding-bottom: 16px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0;
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.025em;
      color: #82aaff;
    }
    .last-updated {
      font-size: 13px;
      color: #7f8c98;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 24px;
      margin-bottom: 24px;
    }
    @media (max-width: 900px) {
      .grid {
        grid-template-columns: 1fr;
      }
    }
    .card {
      background-color: #242424;
      border: 1px solid #333333;
      border-radius: 12px;
      padding: 20px;
    }
    .card-title {
      font-size: 16px;
      font-weight: 600;
      color: #82aaff;
      margin-top: 0;
      margin-bottom: 16px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      border-bottom: 1px solid #333333;
      padding-bottom: 8px;
    }
    .status-badge {
      display: inline-block;
      padding: 6px 14px;
      border-radius: 9999px;
      font-weight: 700;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .status-active { background-color: #223321; color: #c3e88d; }
    .status-inactive { background-color: #3a2125; color: #f07178; }
    .status-loading { background-color: #3a311c; color: #ffcb6b; }
    
    .btn-group {
      display: flex;
      gap: 12px;
      margin-top: 20px;
    }
    .btn {
      flex: 1;
      padding: 12px;
      border-radius: 8px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      border: 2px solid transparent;
      background: transparent;
      transition: background-color 0.15s ease-in-out, color 0.15s ease-in-out, border-color 0.15s ease-in-out;
    }
    .btn-start { border-color: #c3e88d; color: #c3e88d; }
    .btn-start:hover { background-color: #c3e88d; color: #191919; }
    .btn-stop { border-color: #f07178; color: #f07178; }
    .btn-stop:hover { background-color: #f07178; color: #191919; }
    .btn-restart { border-color: #ffcb6b; color: #ffcb6b; }
    .btn-restart:hover { background-color: #ffcb6b; color: #191919; }
    
    .btn:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }
    .data-table {
      width: 100%;
      border-collapse: collapse;
    }
    .data-table td {
      padding: 10px 0;
      border-bottom: 1px solid #333333;
      font-size: 14px;
    }
    .data-table tr:last-child td {
      border-bottom: none;
    }
    .data-label {
      color: #9e9e9e;
    }
    .data-value {
      text-align: right;
      font-weight: 600;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: #c6c6c6;
    }
    .progress-outer {
      background-color: #191919;
      border: 1px solid #333333;
      height: 10px;
      border-radius: 5px;
      overflow: hidden;
      margin-top: 8px;
    }
    .progress-inner {
      background-color: #c792ea;
      height: 100%;
      width: 0%;
      transition: width 0.4s ease-in-out;
    }
    .progress-inner.cache-gpu { background-color: #c3e88d; }
    .progress-inner.cache-cpu { background-color: #82aaff; }
    .progress-inner.gpu-load { background-color: #c792ea; }

    .gpus-container {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 16px;
    }
    @media (max-width: 600px) {
      .gpus-container {
        grid-template-columns: 1fr;
      }
    }
    .gpu-box {
      background-color: #191919;
      border: 1px solid #333333;
      border-radius: 8px;
      padding: 14px;
    }
    .message-banner {
      display: none;
      padding: 12px;
      border-radius: 8px;
      margin-bottom: 20px;
      font-size: 14px;
      font-weight: 600;
      text-align: center;
    }
    .banner-success { background-color: #223321; color: #c3e88d; border: 1px solid #c3e88d; }
    .banner-error { background-color: #3a2125; color: #f07178; border: 1px solid #f07178; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>vLLM Dual-GPU Server Manager & Monitor</h1>
        <div class="last-updated">System monitoring active (port 8001)</div>
      </div>
      <div id="service-badge" class="status-badge status-inactive">offline</div>
    </header>

    <div id="message-box" class="message-banner"></div>

    <div class="grid">
      <!-- CONTROL PANEL CARD -->
      <div class="card">
        <div class="card-title">Server Controls & Status</div>
        <table class="data-table">
          <tr>
            <td class="data-label">Systemd Service Status</td>
            <td class="data-value" id="service-text">Checking...</td>
          </tr>
          <tr>
            <td class="data-label">vLLM Engine Status</td>
            <td class="data-value" id="engine-text">Checking...</td>
          </tr>
          <tr>
            <td class="data-label">Active Model</td>
            <td class="data-value" id="param-model" style="font-size: 12px; word-break: break-all;">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">Tensor Parallel Size</td>
            <td class="data-value" id="param-tp">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">Max Model Context</td>
            <td class="data-value" id="param-max-len">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">KV Cache Format</td>
            <td class="data-value" id="param-kv">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">Execution Mode</td>
            <td class="data-value" id="param-eager">Loading...</td>
          </tr>
        </table>
        <div class="btn-group">
          <button id="btn-start" class="btn btn-start" onclick="sendControl('start')">Start</button>
          <button id="btn-stop" class="btn btn-stop" onclick="sendControl('stop')">Stop</button>
          <button id="btn-restart" class="btn btn-restart" onclick="sendControl('restart')">Restart</button>
        </div>
      </div>

      <!-- PERFORMANCE METRICS CARD -->
      <div class="card">
        <div class="card-title">vLLM Live Cache & Token Statistics</div>
        <table class="data-table">
          <tr>
            <td class="data-label">Max GPU Context Tokens</td>
            <td class="data-value" id="metric-max-context">0</td>
          </tr>
          <tr>
            <td class="data-label">Current Total Tokens In-Use</td>
            <td class="data-value" id="metric-current-tokens">0</td>
          </tr>
          <tr>
            <td class="data-label">GPU KV Cache Usage</td>
            <td class="data-value">
              <span id="metric-gpu-cache-perc">0%</span>
              <div class="progress-outer"><div id="bar-gpu-cache" class="progress-inner cache-gpu"></div></div>
            </td>
          </tr>
          <tr>
            <td class="data-label">CPU Offload Cache Usage</td>
            <td class="data-value">
              <span id="metric-cpu-cache-perc">0%</span>
              <div class="progress-outer"><div id="bar-cpu-cache" class="progress-inner cache-cpu"></div></div>
            </td>
          </tr>
          <tr>
            <td class="data-label">Total Prompts Received</td>
            <td class="data-value" id="metric-prompts">0</td>
          </tr>
          <tr>
            <td class="data-label">Total Generated Tokens</td>
            <td class="data-value" id="metric-generations">0</td>
          </tr>
        </table>
      </div>
    </div>

    <div class="grid">
      <!-- SYSTEM CPU HEALTH -->
      <div class="card">
        <div class="card-title">Host CPU & SSD Storage Health</div>
        <table class="data-table">
          <tr>
            <td class="data-label">CPU Core Layout</td>
            <td class="data-value" id="cpu-layout">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">CPU Utilization</td>
            <td class="data-value" id="cpu-util">0%</td>
          </tr>
          <tr>
            <td class="data-label">CPU Package Temperature</td>
            <td class="data-value" id="cpu-temp">0 Celsius</td>
          </tr>
          <tr>
            <td class="data-label">SSD Mount Point</td>
            <td class="data-value" id="ssd-mount">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">SSD Storage Space</td>
            <td class="data-value" id="ssd-space">Loading...</td>
          </tr>
          <tr>
            <td class="data-label">SSD Disk Utilization</td>
            <td class="data-value">
              <span id="ssd-util-perc">0%</span>
              <div class="progress-outer"><div id="bar-ssd" class="progress-inner gpu-load"></div></div>
            </td>
          </tr>
        </table>
      </div>

      <!-- SYSTEM GPU HEALTH -->
      <div class="card">
        <div class="card-title">NVIDIA Physical GPU Clusters</div>
        <div class="gpus-container" id="gpus-container">
          <div class="gpu-box">
            <div style="font-weight: 600; margin-bottom: 8px;">GPU 0: Loading...</div>
            <div style="font-size: 13px; color: #9ca3af;">Usage: 0%</div>
            <div style="font-size: 13px; color: #9ca3af;">Temp: 0 Celsius</div>
          </div>
          <div class="gpu-box">
            <div style="font-weight: 600; margin-bottom: 8px;">GPU 1: Loading...</div>
            <div style="font-size: 13px; color: #9ca3af;">Usage: 0%</div>
            <div style="font-size: 13px; color: #9ca3af;">Temp: 0 Celsius</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const btnStart = document.getElementById('btn-start');
    const btnStop = document.getElementById('btn-stop');
    const btnRestart = document.getElementById('btn-restart');
    const messageBox = document.getElementById('message-box');

    function showMessage(text, isError = false) {
      messageBox.textContent = text;
      messageBox.className = 'message-banner ' + (isError ? 'banner-error' : 'banner-success');
      messageBox.style.display = 'block';
      setTimeout(() => {
        messageBox.style.display = 'none';
      }, 5000);
    }

    async function sendControl(action) {
      btnStart.disabled = true;
      btnStop.disabled = true;
      btnRestart.disabled = true;
      showMessage('Sending systemd ' + action + ' command...');
      
      try {
        const response = await fetch('/api/vllm/' + action, { method: 'POST' });
        const data = await response.json();
        if (data.success) {
          showMessage('Success: ' + data.message);
        } else {
          showMessage('Error: ' + data.error, true);
        }
      } catch (err) {
        showMessage('Network error executing command', true);
      }
      
      setTimeout(updateStats, 1500);
    }

    async function updateStats() {
      try {
        const response = await fetch('/stats');
        const data = await response.json();

        // Service Badge
        const badge = document.getElementById('service-badge');
        badge.textContent = data.service_status;
        if (data.service_status === 'active') {
          badge.className = 'status-badge status-active';
        } else if (data.service_status === 'inactive' || data.service_status === 'failed') {
          badge.className = 'status-badge status-inactive';
        } else {
          badge.className = 'status-badge status-loading';
        }

        // Button states & Visibility conditions
        if (data.service_status === 'active') {
          btnStart.style.display = 'none';
          btnStop.style.display = 'inline-block';
          btnRestart.style.display = 'inline-block';
          
          btnStart.disabled = true;
          btnStop.disabled = false;
          btnRestart.disabled = false;
        } else if (data.service_status === 'inactive' || data.service_status === 'failed') {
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
          
          btnStart.disabled = true;
          btnStop.disabled = true;
          btnRestart.disabled = true;
        }

        // Table
        document.getElementById('service-text').textContent = data.service_status;
        document.getElementById('engine-text').textContent = data.vllm.status;
        document.getElementById('param-model').textContent = data.parameters.model;
        document.getElementById('param-tp').textContent = data.parameters.tensor_parallel_size;
        document.getElementById('param-max-len').textContent = data.parameters.max_model_len;
        document.getElementById('param-kv').textContent = data.parameters.kv_cache_dtype;
        document.getElementById('param-eager').textContent = data.parameters.enforce_eager === 'Enabled' ? 'Eager Mode' : 'CUDA Graphs';

        // Cache and tokens
        document.getElementById('metric-max-context').textContent = data.vllm.max_context_tokens_gpu.toLocaleString();
        document.getElementById('metric-current-tokens').textContent = data.vllm.current_context_tokens_total.toLocaleString();
        
        document.getElementById('metric-gpu-cache-perc').textContent = data.vllm.gpu_cache_usage_percentage + '%';
        document.getElementById('bar-gpu-cache').style.width = data.vllm.gpu_cache_usage_percentage + '%';
        
        document.getElementById('metric-cpu-cache-perc').textContent = data.vllm.cpu_cache_usage_percentage + '%';
        document.getElementById('bar-cpu-cache').style.width = data.vllm.cpu_cache_usage_percentage + '%';

        document.getElementById('metric-prompts').textContent = data.vllm.prompt_tokens_total.toLocaleString();
        document.getElementById('metric-generations').textContent = data.vllm.generation_tokens_total.toLocaleString();

        // CPU
        document.getElementById('cpu-layout').textContent = 'AMD/Intel Hardware Cluster';
        document.getElementById('cpu-util').textContent = data.cpu.usage_percentage + '%';
        document.getElementById('cpu-temp').textContent = (data.cpu.temperature_celsius !== null ? data.cpu.temperature_celsius + ' Celsius' : 'N/A');

        // SSD
        if (data.ssd) {
          document.getElementById('ssd-mount').textContent = data.ssd.mount_point;
          document.getElementById('ssd-space').textContent = data.ssd.used_gb + ' / ' + data.ssd.total_gb + ' (Free: ' + data.ssd.free_gb + ')';
          document.getElementById('ssd-util-perc').textContent = data.ssd.use_percentage + '%';
          document.getElementById('bar-ssd').style.width = data.ssd.use_percentage + '%';
        }

        // GPUs
        const gpusContainer = document.getElementById('gpus-container');
        gpusContainer.innerHTML = '';
        if (data.gpus && data.gpus.length > 0) {
          data.gpus.forEach(gpu => {
            const memUsedGb = (gpu.memory_used_mb / 1024).toFixed(1);
            const memTotalGb = (gpu.memory_total_mb / 1024).toFixed(1);
            gpusContainer.innerHTML += \`
              <div class="gpu-box">
                <div style="font-weight: 600; margin-bottom: 8px;">GPU \${gpu.index}: \${gpu.name}</div>
                <div style="font-size: 13px; color: #9ca3af; margin-bottom: 4px;">Utilization: \${gpu.usage_percentage}%</div>
                <div style="font-size: 13px; color: #9ca3af; margin-bottom: 4px;">VRAM: \${memUsedGb} GB / \${memTotalGb} GB</div>
                <div style="font-size: 13px; color: #9ca3af; margin-bottom: 8px;">Temperature: \${gpu.temperature_celsius} Celsius</div>
                <div class="progress-outer"><div class="progress-inner gpu-load" style="width: \${gpu.usage_percentage}%"></div></div>
              </div>
            \`;
          });
        } else {
          gpusContainer.innerHTML = '<div style="color: #ef4444; font-size: 14px; font-weight: 600;">No NVIDIA GPUs Detected or driver querying failed</div>';
        }

      } catch (err) {
        console.error('Error fetching stats:', err);
      }
    }

    setInterval(updateStats, 2000);
    updateStats();
  </script>
</body>
</html>
  `);
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(
    `Express wrapped monitor server is running on http://0.0.0.0:${PORT}`,
  );
});
