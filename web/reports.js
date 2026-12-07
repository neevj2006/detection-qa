function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function show(id, report, render) {
  const container = document.getElementById(id);
  try {
    const response = await fetch(`/api/report/${report}`);
    if (!response.ok) throw new Error(`Report unavailable (${response.status}).`);
    container.replaceChildren();
    render(container, await response.json());
  } catch (error) {
    container.textContent = error.message;
  }
}

function table(headers, rows) {
  const result = node("table");
  const header = result.createTHead().insertRow();
  for (const name of headers) {
    const th = node("th", name);
    th.scope = "col";
    header.append(th);
  }
  const body = result.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) tr.append(node("td", value));
  }
  return result;
}

const pct = value => value === null ? "—" : `${(100 * value).toFixed(1)}%`;
const stat = value => value === null ? "—" : value.toFixed(3);

show("qa", "qa", (root, report) => {
  root.append(table(["Batch / ~15% budget", "Reviewed", "False positives caught", "Random FP yield",
    "All errors caught", "Random all-error yield"],
    Object.entries(report).map(([split, batch]) => {
      const point = batch.curve[15];
      return [split === "val" ? "Czech validation" : "India new streets",
        `${point.reviewed} / ${batch.primary_detections} (${pct(point.review_fraction)})`,
        pct(point.fp_recall), pct(point.random_fp_recall), pct(point.all_error_recall),
        pct(point.random_all_error_recall)];
    })));
  root.append(node("p", "A detection review can surface false positives. Misses require inspecting the source image and are included in the all-errors denominator."));
  const image = document.getElementById("curve");
  image.src = "/api/report/flagging_curve";
  image.hidden = false;
});

show("drift", "drift", (root, drift) => {
  root.append(node("p", `Compared with ${drift.reference}. An alert needs p ≤ ${drift.per_test_alpha} and the minimum effect shown below.`));
  const grid = node("div", undefined, "comparisons");
  for (const comparison of Object.values(drift.comparisons)) {
    const card = node("article", undefined, "panel");
    card.append(node("h3", comparison.title),
      node("p", comparison.status, comparison.status === "Drift detected" ? "alert" : "clear"),
      node("p", `${comparison.reference_images} reference images · ${comparison.candidate_images} candidate images · ${comparison.assessed_signals}/5 signals tested`),
      table(["Signal", "Effect / min", "p", "Alert"], Object.entries(comparison.tests).map(([name, test]) =>
        [name, `${stat(test.effect)} / ${test.threshold}`, test.p !== null && test.p < 0.001 ? "<0.001" : stat(test.p),
         test.alert === null ? "Insufficient" : test.alert ? "Yes" : "No"])));
    const mix = comparison.tests["class mix"];
    if (mix.effect !== null) {
      const details = node("details");
      details.append(node("summary", "Predicted class shares"), table(
        ["Class", "Reference", "Candidate"],
        ["D00", "D10", "D20", "D40"].map((name, index) =>
          [name, pct(mix.reference_share[index]), pct(mix.candidate_share[index])])
      ));
      card.append(details);
    }
    grid.append(card);
  }
  root.append(grid, node("p", "Effects use KS distance for numeric signals and total variation for class mix. Confidence uses the median for each image with detections."));
});

show("boston", "boston311", (root, report) => {
  const weeks = [...new Set(report.weekly.map(row => row.week))];
  const label = node("label", "Week starting ");
  const selector = node("select");
  selector.append(new Option(`All of ${report.year}`, ""), ...weeks.map(week => new Option(week, week)));
  label.append(selector);
  const chart = node("div");
  function draw() {
    const totals = new Map();
    for (const row of report.weekly) {
      if ((selector.value && row.week !== selector.value) || row.neighborhood === "Unspecified") continue;
      totals.set(row.neighborhood, (totals.get(row.neighborhood) || 0) + row.reports);
    }
    const rank = [...totals].sort((a, b) => b[1] - a[1]).slice(0, 8);
    chart.replaceChildren(...rank.flatMap(([name, count]) => {
      const bar = node("div", undefined, "bar");
      bar.setAttribute("aria-hidden", "true");
      bar.style.width = `${100 * count / rank[0][1]}%`;
      return [node("div", `${name} · ${count.toLocaleString()}`), bar];
    }));
  }
  selector.addEventListener("change", draw);
  root.append(label, chart);
  draw();
});
