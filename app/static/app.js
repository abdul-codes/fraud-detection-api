/* Card Fraud Scoring demo: loads model metadata + held-out examples, calls /api/score. */
(() => {
  "use strict";

  const state = {
    info: null,
    examples: [],
    selectedId: null,
    scoring: false,
  };

  const $ = (id) => document.getElementById(id);
  const pct = (value, digits = 1) => `${(Number(value) * 100).toFixed(digits)}%`;
  const fixed = (value, digits = 3) => Number(value).toFixed(digits);
  const money = (value, digits = 2) =>
    Number(value).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const timeLabel = (seconds) => `t+${(Number(seconds) / 3600).toFixed(1)}h`;

  function transactionPayload(example) {
    return { time_seconds: example.time_seconds, amount: example.amount, v: example.v };
  }

  function setText(id, text) {
    const el = $(id);
    if (el) el.textContent = text;
  }

  function addRow(tbody, label, value, sub) {
    const tr = document.createElement("tr");
    const th = document.createElement("td");
    th.textContent = label;
    const td = document.createElement("td");
    td.textContent = value;
    if (sub) {
      const small = document.createElement("span");
      small.className = "sub";
      small.textContent = sub;
      td.appendChild(small);
    }
    tr.append(th, td);
    tbody.appendChild(tr);
  }

  function renderInfo() {
    const info = state.info;
    const metrics = info.test_metrics;
    const ranking = metrics.ranking;
    const cls = metrics.classification;
    const cost = metrics.cost;
    const base = metrics.baselines;
    const baseline = info.model_comparison.logistic_regression.validation.pr_auc;
    const dataset = info.dataset;
    const test = info.split.test;
    const savedPct = base.no_model_cost > 0 ? metrics.cost_saved_vs_no_model / base.no_model_cost : 0;

    setText("dataset-note",
      `Trained on ${dataset.rows.toLocaleString("en-US")} real card transactions (${dataset.frauds} frauds, ${pct(dataset.fraud_rate, 2)}). Scored on the most recent ${test.rows.toLocaleString("en-US")} payments.`);

    setText("stat-pr-auc", fixed(ranking.pr_auc));
    const baselineEl = $("stat-pr-auc")?.parentElement?.querySelector("span");
    if (baselineEl) baselineEl.textContent = `vs. ${fixed(baseline)} baseline`;
    setText("stat-recall", pct(cls.recall));
    setText("stat-recall-detail", `${cls.true_positives} of ${cls.true_positives + cls.false_negatives} frauds caught`);
    setText("stat-precision", pct(cls.precision));
    setText("stat-precision-detail", `${cls.true_positives} of ${cls.flagged} alerts are fraud`);
    setText("stat-review-rate", pct(cls.flag_rate, 2));
    setText("stat-review-detail", `${cls.flagged} alerts in ${test.rows.toLocaleString("en-US")} payments`);
    setText("stat-threshold", fixed(info.decision_threshold, 4));

    const body = $("eval-body");
    if (body) {
      body.replaceChildren();
      addRow(body, "PR-AUC (average precision)", fixed(ranking.pr_auc),
        `Validation baseline (logistic regression): ${fixed(baseline)}`);
      addRow(body, "ROC-AUC", fixed(ranking.roc_auc));
      addRow(body, "Precision", pct(cls.precision),
        `${cls.true_positives} true alerts out of ${cls.flagged} flagged`);
      addRow(body, "Recall", pct(cls.recall),
        `${cls.true_positives} of ${cls.true_positives + cls.false_negatives} frauds caught`);
      addRow(body, "Review rate", pct(cls.flag_rate, 2),
        `${cls.flagged} of ${test.rows.toLocaleString("en-US")} payments sent to review`);
      addRow(body, "Decision threshold", fixed(info.decision_threshold, 4),
        `Chosen on validation at a review cost of ${money(info.review_cost)} units`);
    }
    setText("eval-rows-chip", `${test.rows.toLocaleString("en-US")} rows · ${test.frauds} frauds`);

    setText("cost-review-cost", money(info.review_cost));
    setText("cost-no-model", money(base.no_model_cost));
    setText("cost-model", money(cost.cost));
    setText("cost-saved", money(metrics.cost_saved_vs_no_model));
    setText("cost-saved-pct", pct(savedPct, 0));
    setText("cost-flag-rate", pct(cls.flag_rate, 2));
    const fill = $("savings-fill");
    if (fill) fill.style.width = `${Math.max(0, Math.min(1, savedPct)) * 100}%`;

    const limitations = $("limitations-list");
    if (limitations && Array.isArray(info.limitations)) {
      limitations.replaceChildren();
      info.limitations.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item;
        limitations.appendChild(li);
      });
    }
  }

  function renderSamples() {
    const list = $("sample-list");
    if (!list) return;
    list.replaceChildren();
    state.examples.forEach((example, index) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.dataset.id = example.id;
      btn.setAttribute("aria-pressed", "false");

      const left = document.createElement("span");
      const name = document.createElement("span");
      name.className = "case-name";
      name.textContent = `Case ${index + 1}`;
      const meta = document.createElement("span");
      meta.className = "case-meta";
      meta.textContent = `${timeLabel(example.time_seconds)} in test window · 28 features`;
      left.append(name, meta);

      const right = document.createElement("span");
      right.className = "case-amount";
      right.textContent = money(example.amount);

      btn.append(left, right);
      btn.addEventListener("click", () => selectExample(example.id));
      list.appendChild(btn);
    });
  }

  function resetResult() {
    const result = $("result");
    if (result) result.hidden = true;
    const idle = $("result-idle");
    if (idle) idle.hidden = false;
    const error = $("result-error");
    if (error) error.hidden = true;
  }

  function selectExample(id) {
    const example = state.examples.find((item) => item.id === id);
    if (!example) return;
    state.selectedId = id;
    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.id === id ? "true" : "false");
    });
    setText("sample-amount", money(example.amount));
    setText("sample-time", timeLabel(example.time_seconds));
    const pre = $("request-json");
    if (pre) pre.textContent = JSON.stringify(transactionPayload(example), null, 2);
    resetResult();
    const scoreButton = $("score-btn");
    if (scoreButton && !state.scoring) {
      scoreButton.disabled = false;
      scoreButton.textContent = "Score transaction";
    }
  }

  function showError(message) {
    const error = $("result-error");
    if (!error) return;
    error.textContent = message;
    error.hidden = false;
    resetResult();
    error.hidden = false;
  }

  function outcomeFor(decision, actualLabel) {
    const predictedPositive = decision === "review";
    const actualPositive = actualLabel === "fraud";
    if (predictedPositive && actualPositive) {
      return {
        label: "Fraud caught",
        tone: "good",
        explain: "The model flagged this payment for review and it was fraud. A true positive.",
      };
    }
    if (!predictedPositive && actualPositive) {
      return {
        label: "Fraud missed",
        tone: "bad",
        explain: "The payment scored below the threshold and was approved, but it was fraud. No model catches every fraud at this review capacity.",
      };
    }
    if (predictedPositive && !actualPositive) {
      return {
        label: "Legitimate payment flagged",
        tone: "warn",
        explain: "A legitimate payment was sent to review. A false positive is the cost of catching more fraud; the threshold balances that cost against missed losses.",
      };
    }
    return {
      label: "Legitimate payment cleared",
      tone: "good",
      explain: "The payment scored below the threshold and was not fraud. Approved without a review.",
    };
  }

  function renderResult(data, example) {
    const score = Number(data.risk_score);
    const decision = data.decision;
    const threshold = Number(data.threshold);
    const outcome = outcomeFor(decision, example.actual_label);

    const result = $("result");
    const idle = $("result-idle");
    if (idle) idle.hidden = true;
    if (result) result.hidden = false;

    setText("result-score", fixed(score, 4));
    const pill = $("result-decision");
    if (pill) {
      pill.textContent = decision === "review" ? "Review" : "Approve";
      pill.className = `decision-pill ${decision === "review" ? "review" : "approve"}`;
    }
    const meter = $("risk-meter");
    if (meter) {
      meter.style.setProperty("--score", `${Math.max(0, Math.min(1, score)) * 100}%`);
      meter.style.setProperty("--threshold", `${Math.max(0, Math.min(1, threshold)) * 100}%`);
      meter.setAttribute("aria-label", `Risk score ${fixed(score, 4)} against threshold ${fixed(threshold, 4)}`);
    }
    setText("threshold-legend", `Threshold ${fixed(threshold, 4)}`);
    setText("result-threshold", fixed(threshold, 4));
    setText("result-actual", example.actual_label === "fraud" ? "Fraud" : "Legitimate");
    setText("result-outcome", outcome.label);
    const explain = $("result-explain");
    if (explain) {
      explain.textContent = outcome.explain;
      explain.className = `result-explain ${outcome.tone}`;
    }
    setText("result-tag", example.tag);
  }

  async function scoreSelected() {
    if (state.scoring || !state.selectedId) return;
    const example = state.examples.find((item) => item.id === state.selectedId);
    if (!example) return;
    const button = $("score-btn");
    state.scoring = true;
    if (button) {
      button.disabled = true;
      button.textContent = "Scoring...";
    }
    try {
      const response = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(transactionPayload(example)),
      });
      let body = null;
      try { body = await response.json(); } catch (_) { body = null; }
      if (!response.ok) {
        let detail = `Scoring failed (HTTP ${response.status}).`;
        if (body && typeof body.detail === "string") detail = body.detail;
        if (body && Array.isArray(body.detail)) detail = body.detail.map((item) => item.msg || "Invalid input").join(" ");
        throw new Error(detail);
      }
      renderResult(body, example);
    } catch (error) {
      showError(error instanceof Error ? error.message : "Scoring failed. Please try again.");
    } finally {
      state.scoring = false;
      if (button) {
        button.disabled = false;
        button.textContent = "Score transaction";
      }
    }
  }

  async function init() {
    const scoreButton = $("score-btn");
    if (scoreButton) scoreButton.addEventListener("click", scoreSelected);
    try {
      const [infoResponse, examplesResponse] = await Promise.all([
        fetch("/api/model-info"),
        fetch("/api/examples"),
      ]);
      if (!infoResponse.ok || !examplesResponse.ok) throw new Error("Could not load the model demo data.");
      state.info = await infoResponse.json();
      state.examples = await examplesResponse.json();
      renderInfo();
      renderSamples();
      if (state.examples.length) selectExample(state.examples[0].id);
    } catch (error) {
      showError("Could not load the model demo data. Check that the API is running.");
      if (scoreButton) scoreButton.disabled = true;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
