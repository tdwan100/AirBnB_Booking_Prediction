const form = document.querySelector("#prediction-form");
const userIdInput = document.querySelector("#user-id");
const predictButton = document.querySelector("#predict-button");
const sampleButton = document.querySelector("#sample-button");
const message = document.querySelector("#message");
const results = document.querySelector("#results");
const rankingList = document.querySelector("#ranking-list");
const statusDot = document.querySelector("#status-dot");
const modelStatus = document.querySelector("#model-status");

function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? "var(--coral-dark)" : "var(--teal)";
}

function formatProbability(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function renderPrediction(payload) {
  const top = payload.ranking[0];
  document.querySelector("#predicted-country").textContent = payload.predicted_country;
  document.querySelector("#predicted-confidence").textContent = formatProbability(
    top.probability,
  );
  document.querySelector("#prediction-context").textContent =
    payload.predicted_country === "NDF"
      ? `For ${payload.user_id}, the model ranks “no destination found” above a completed booking.`
      : `For ${payload.user_id}, ${payload.predicted_country} is the highest-ranked first destination.`;
  document.querySelector("#model-version").textContent =
    `model ${payload.model_version}`;

  rankingList.replaceChildren();
  payload.ranking.forEach((item, index) => {
    const row = document.createElement("li");
    row.className = "ranking-item";

    const rank = document.createElement("span");
    rank.className = "rank";
    rank.textContent = String(index + 1).padStart(2, "0");

    const country = document.createElement("span");
    country.className = "country";
    country.textContent = item.country;

    const track = document.createElement("span");
    track.className = "bar-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = formatProbability(item.probability);
    track.append(fill);

    const probability = document.createElement("span");
    probability.className = "probability";
    probability.textContent = formatProbability(item.probability);

    row.append(rank, country, track, probability);
    rankingList.append(row);
  });

  results.classList.remove("is-hidden");
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function requestPrediction(userId) {
  predictButton.disabled = true;
  predictButton.textContent = "Scoring…";
  setMessage("Building the ranked prediction.");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }
    renderPrediction(payload);
    setMessage("Prediction complete.");
  } catch (error) {
    results.classList.add("is-hidden");
    setMessage(error.message || "Prediction failed.", true);
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const userId = userIdInput.value.trim();
  if (!userId) {
    setMessage("Enter a user ID or choose a sample user.", true);
    userIdInput.focus();
    return;
  }
  requestPrediction(userId);
});

sampleButton.addEventListener("click", async () => {
  sampleButton.disabled = true;
  setMessage("Loading a sample user.");
  try {
    const response = await fetch("/api/sample-user");
    if (!response.ok) {
      throw new Error("A sample user is not available.");
    }
    const payload = await response.json();
    userIdInput.value = payload.user_id;
    await requestPrediction(payload.user_id);
  } catch (error) {
    setMessage(error.message || "Could not load a sample user.", true);
  } finally {
    sampleButton.disabled = false;
  }
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) {
      throw new Error("Model unavailable");
    }
    const payload = await response.json();
    statusDot.classList.add("is-ready");
    modelStatus.textContent = `${payload.feature_store_users.toLocaleString()} users ready`;
  } catch {
    statusDot.classList.add("is-error");
    modelStatus.textContent = "Model unavailable";
  }
}

checkHealth();
