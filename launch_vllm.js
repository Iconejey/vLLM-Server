import fs from "fs";

try {
  const configs = JSON.parse(fs.readFileSync("configs.json", "utf8"));
  let activeName = "Single 27B Coder";
  try {
    if (fs.existsSync("active_config.json")) {
      const activeData = JSON.parse(
        fs.readFileSync("active_config.json", "utf8"),
      );
      activeName = activeData.selected || activeData.name || "Single 27B Coder";
    }
  } catch (e) {
    // fallback
  }

  const config = configs.find((c) => c.name === activeName) || configs[0];

  if (config.services.length === 1) {
    const service = config.services[0];
    const envs = Object.entries(service.environment_variables)
      .map(([k, v]) => `export ${k}="${v}"`)
      .join("\n");
    let args = Object.entries(service.vllm_arguments)
      .map(([k, v]) => {
        if (typeof v === "boolean") {
          return v ? `--${k.replace(/_/g, "-")}` : "";
        }
        return `--${k.replace(/_/g, "-")} "${v}"`;
      })
      .filter(Boolean)
      .join(" ");

    // Append default extra arguments
    if (!args.includes("--api-key")) {
      args += ' --api-key "$VLLM_API_KEY"';
    }
    if (!args.includes("--enable-auto-tool-choice")) {
      args += " --enable-auto-tool-choice";
    }
    if (!args.includes("--tool-call-parser")) {
      args += " --tool-call-parser hermes";
    }

    console.log(
      `${envs}\nexec python3 -m vllm.entrypoints.openai.api_server ${args}`,
    );
  } else {
    // Multiple services
    const startCommands = [];
    config.services.forEach((service, index) => {
      const envs = Object.entries(service.environment_variables)
        .map(([k, v]) => `${k}="${v}"`)
        .join(" ");
      let args = Object.entries(service.vllm_arguments)
        .map(([k, v]) => {
          if (typeof v === "boolean") {
            return v ? `--${k.replace(/_/g, "-")}` : "";
          }
          return `--${k.replace(/_/g, "-")} "${v}"`;
        })
        .filter(Boolean)
        .join(" ");

      const isDiffusion =
        service.vllm_arguments.diffusion_load_format === "diffusers" ||
        service.vllm_arguments.omni === true;

      if (index > 0) {
        const prevService = config.services[index - 1];
        const prevPort = prevService.vllm_arguments.port;
        if (prevPort) {
          startCommands.push(
            'echo "Waiting for service on port ' +
              prevPort +
              " (PID $pid_" +
              (index - 1) +
              ') to start serving..."',
            'while ! timeout 1 bash -c "cat < /dev/null > /dev/tcp/127.0.0.1/' +
              prevPort +
              '" 2>/dev/null; do',
            "  if ! kill -0 $pid_" + (index - 1) + " 2>/dev/null; then",
            '    echo "Previous service on port ' +
              prevPort +
              " (PID $pid_" +
              (index - 1) +
              ') died before becoming healthy!"',
            "    exit 1",
            "  fi",
            "  sleep 2",
            "done",
            'echo "Service on port ' +
              prevPort +
              ' is online. Proceeding to launch next service..."',
          );
        }
      }

      if (isDiffusion) {
        startCommands.push(
          `${envs} python3 serve_diffusion.py ${args} > vllm_service_${index}.log 2>&1 &`,
          `pid_${index}=$!`,
        );
      } else {
        // Append default extra arguments
        if (!args.includes("--api-key")) {
          args += ' --api-key "$VLLM_API_KEY"';
        }
        if (!args.includes("--enable-auto-tool-choice")) {
          args += " --enable-auto-tool-choice";
        }
        if (!args.includes("--tool-call-parser")) {
          args += " --tool-call-parser hermes";
        }

        startCommands.push(
          `${envs} python3 -m vllm.entrypoints.openai.api_server ${args} > vllm_service_${index}.log 2>&1 &`,
          `pid_${index}=$!`,
        );
      }
    });

    const pidsList = config.services.map((_, idx) => `\$pid_${idx}`).join(" ");
    console.log(startCommands.join("\n"));
    console.log(`
trap "echo Stopping services...; kill ${pidsList} 2>/dev/null; exit" SIGINT SIGTERM
echo "Both services running in background. Monitoring..."
pids="${pidsList}"
while true; do
  for pid in \$pids; do
    if ! kill -0 \$pid 2>/dev/null; then
      echo "Service with PID \$pid has stopped. Stopping all other services..."
      kill \$pids 2>/dev/null
      exit 1
    fi
  done
  sleep 2
done
`);
  }
} catch (err) {
  console.error("Error launching vllm: ", err.message);
  process.exit(1);
}
