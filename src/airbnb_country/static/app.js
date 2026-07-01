const COUNTRY_NAMES = {
  AU: "Australia",
  CA: "Canada",
  DE: "Germany",
  ES: "Spain",
  FR: "France",
  GB: "United Kingdom",
  IT: "Italy",
  NL: "Netherlands",
  PT: "Portugal",
  US: "United States",
};

const form = document.querySelector("#prediction-form");
const predictorCard = document.querySelector(".predictor-card");
const userIdInput = document.querySelector("#user-id");
const predictButton = document.querySelector("#predict-button");
const predictButtonLabel = predictButton.querySelector("span");
const sampleButton = document.querySelector("#sample-button");
const resetButton = document.querySelector("#reset-button");
const message = document.querySelector("#message");
const emptyState = document.querySelector("#empty-state");
const results = document.querySelector("#results");
const rankingList = document.querySelector("#ranking-list");
const statusDot = document.querySelector("#status-dot");
const modelStatus = document.querySelector("#model-status");
const bookingGauge = document.querySelector("#booking-gauge");

function setMessage(text, state = "") {
  message.textContent = text;
  message.classList.toggle("is-error", state === "error");
  message.classList.toggle("is-success", state === "success");
}

function formatProbability(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function countryName(code) {
  return COUNTRY_NAMES[code] || code;
}

function setBusy(isBusy) {
  predictButton.disabled = isBusy;
  sampleButton.disabled = isBusy;
  userIdInput.disabled = isBusy;
  predictorCard.setAttribute("aria-busy", String(isBusy));
  predictButtonLabel.textContent = isBusy ? "Scoring…" : "Predict";
}

function makeRankingRow(item, index) {
  const row = document.createElement("li");
  row.className = "ranking-item";

  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = String(index + 1).padStart(2, "0");

  const label = document.createElement("div");
  label.className = "country-label";
  const code = document.createElement("strong");
  code.textContent = item.country;
  const name = document.createElement("span");
  name.textContent = countryName(item.country);
  label.append(code, name);

  const track = document.createElement("span");
  track.className = "bar-track";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.className = "bar-fill";
  fill.dataset.width = formatProbability(item.probability);
  track.append(fill);

  const probability = document.createElement("span");
  probability.className = "probability";
  probability.textContent = formatProbability(item.probability);

  row.append(rank, label, track, probability);
  return row;
}

function renderPrediction(payload) {
  const top = payload.country_ranking[0];
  const bookingProbability = payload.booking_probability;

  document.querySelector("#predicted-country").textContent = payload.predicted_country;
  document.querySelector("#predicted-country-name").textContent = countryName(
    payload.predicted_country,
  );
  document.querySelector("#prediction-confidence").textContent =
    `${formatProbability(top.probability)} conditional probability · rank 1`;
  document.querySelector("#result-user-id").textContent = payload.user_id;
  document.querySelector("#result-language").textContent =
    payload.input_language.toUpperCase();
  document.querySelector("#result-horizon").textContent =
    `${payload.outcome_horizon_days} days`;
  document.querySelector("#booking-probability").textContent =
    formatProbability(bookingProbability);
  document.querySelector("#booking-copy").textContent =
    `Calibrated estimate learned from supplied booking outcomes over ${payload.outcome_horizon_days} days.`;
  document.querySelector("#model-version").textContent =
    `model ${payload.model_version}`;
  bookingGauge.style.setProperty(
    "--gauge-value",
    `${Math.max(0, Math.min(1, bookingProbability)) * 360}deg`,
  );

  rankingList.replaceChildren(
    ...payload.country_ranking.map((item, index) => makeRankingRow(item, index)),
  );

  emptyState.classList.add("is-hidden");
  results.classList.remove("is-hidden");
  requestAnimationFrame(() => {
    rankingList.querySelectorAll(".bar-fill").forEach((bar) => {
      bar.style.width = bar.dataset.width;
    });
  });

  if (window.matchMedia("(max-width: 1040px)").matches) {
    predictorCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function requestPrediction(userId) {
  setBusy(true);
  setMessage("Scoring the signup snapshot…");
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
    setMessage("Prediction ready.", "success");
  } catch (error) {
    results.classList.add("is-hidden");
    emptyState.classList.remove("is-hidden");
    setMessage(error.message || "Prediction failed.", "error");
  } finally {
    setBusy(false);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const userId = userIdInput.value.trim();
  if (!userId) {
    setMessage("Enter a user ID or load a dataset user.", "error");
    userIdInput.focus();
    return;
  }
  requestPrediction(userId);
});

sampleButton.addEventListener("click", async () => {
  setBusy(true);
  setMessage("Loading a user from the supplied dataset…");
  try {
    const response = await fetch("/api/sample-user");
    if (!response.ok) {
      throw new Error("A dataset user is not available.");
    }
    const payload = await response.json();
    userIdInput.value = payload.user_id;
    setBusy(false);
    await requestPrediction(payload.user_id);
  } catch (error) {
    setMessage(error.message || "Could not load a dataset user.", "error");
    setBusy(false);
  }
});

resetButton.addEventListener("click", () => {
  results.classList.add("is-hidden");
  emptyState.classList.remove("is-hidden");
  rankingList.replaceChildren();
  userIdInput.value = "";
  setMessage("");
  userIdInput.focus();
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) {
      throw new Error("Model unavailable");
    }
    const payload = await response.json();
    statusDot.classList.add("is-ready");
    modelStatus.textContent =
      `Model online · ${payload.feature_store_users.toLocaleString()} users`;
  } catch {
    statusDot.classList.add("is-error");
    modelStatus.textContent = "Model unavailable";
  }
}

async function loadModelEvidence() {
  const ndcg = document.querySelector("#evidence-ndcg");
  const bookingAuc = document.querySelector("#evidence-booking-auc");
  const folds = document.querySelector("#evidence-folds");
  try {
    const response = await fetch("/api/model-evidence");
    if (!response.ok) {
      throw new Error("Model evidence unavailable");
    }
    const payload = await response.json();
    ndcg.textContent = payload.primary_ndcg_at_5.toFixed(3);
    bookingAuc.textContent = payload.booking_roc_auc.toFixed(3);
    folds.textContent = `${payload.rolling_fold_count} folds`;
    document.querySelector("#evidence-holdout-primary").textContent =
      payload.final_holdout;
    document.querySelector("#evidence-holdout-booking").textContent =
      payload.final_holdout;
  } catch {
    ndcg.textContent = "Unavailable";
    bookingAuc.textContent = "Unavailable";
    folds.textContent = "Unavailable";
  }
}

checkHealth();
loadModelEvidence();
