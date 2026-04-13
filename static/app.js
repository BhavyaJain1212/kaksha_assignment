const statusEl = document.getElementById("status");
const reportOutputEl = document.getElementById("reportOutput");
const runButton = document.getElementById("runButton");
const loadButton = document.getElementById("loadButton");
const promptStrategyEl = document.getElementById("promptStrategy");
const forceMockEl = document.getElementById("forceMock");

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? "#b42318" : "";
}

function renderReport(report) {
  reportOutputEl.textContent = JSON.stringify(report, null, 2);
}

async function loadLatestReport() {
  setStatus("Loading latest report...");
  try {
    const response = await fetch("/report");
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || "Failed to load report.");
    }
    renderReport(payload);
    setStatus("Loaded latest teacher report.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function runPipeline() {
  setStatus("Running pipeline...");
  runButton.disabled = true;

  try {
    const response = await fetch("/run-pipeline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt_strategy: promptStrategyEl.value,
        force_mock_llm: forceMockEl.checked,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || "Pipeline execution failed.");
    }
    renderReport(payload);
    setStatus("Pipeline finished successfully.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    runButton.disabled = false;
  }
}

runButton.addEventListener("click", runPipeline);
loadButton.addEventListener("click", loadLatestReport);

