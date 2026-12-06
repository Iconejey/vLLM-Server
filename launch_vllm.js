import fs from "fs";

function formatArg(k, v) {
  if (typeof v === "boolean") {
    return v ? `--${k.replace(/_/g, "-")}` : "";
  }
  if (typeof v === "object" && v !== null) {
    return `--${k.replace(/_/g, "-")} '${JSON.stringify(v)}'`;
  }
  if (typeof v === "string" && (v.startsWith("{") || v.startsWith("["))) {
    return `--${k.replace(/_/g, "-")} '${v}'`;
  }
  return `--${k.replace(/_/g, "-")} "${v}"`;
}

try {
  const configs = JSON.parse(fs.readFileSync("configs.json", "utf8"));
  let activeName = "Single 27B Coder Qwen 3.8";
  try {
    if (fs.existsSync("active_config.json")) {
      const activeData = JSON.parse(
        fs.readFileSync("active_config.json", "utf8"),
      );
      activeName =
        activeData.selected || activeData.name || "Single 27B Coder Qwen 3.8";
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
      .map(([k, v]) => formatArg(k, v))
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
        .map(([k, v]) => formatArg(k, v))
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

      startCommands.push(
        `${envs} python3 -m vllm.entrypoints.openai.api_server ${args} &`,
      );
    });

    console.log(`${startCommands.join("\n")}\nwait`);
  }
} catch (error) {
  console.error("Error generating launch command:", error);
  process.exit(1);
}
