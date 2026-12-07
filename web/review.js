const el = (id) => document.getElementById(id);
const names = ["Longitudinal crack (D00)", "Transverse crack (D10)", "Alligator crack (D20)", "Pothole (D40)"];
const status = el("status");
let item = null;
let loading = false;

function setLoading(value) {
  loading = value;
  for (const id of ["split", "scope", "accept", "reject", "replacement"]) el(id).disabled = value;
  el("relabel").querySelector("button").disabled = value;
}

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

function draw() {
  if (!item) return;
  const canvas = el("overlay");
  canvas.width = item.width;
  canvas.height = item.height;
  const ctx = canvas.getContext("2d");
  function stroke(box, color, dashed = false) {
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(3, canvas.width / 180);
    ctx.setLineDash(dashed ? [9, 6] : []);
    ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
  }
  for (const box of item.boxes) {
    if (box.id === item.id) continue;
    if (box.size === item.size) stroke(box, "#68dcff");
    else if (el("alternate").checked) stroke(box, "#f4b4ff", true);
  }
  stroke(item, "#ffde57");
}

async function load() {
  setLoading(true);
  try {
    const {item: next, reviewed, flagged} = await json(
      `/api/queue?split=${el("split").value}&scope=${el("scope").value}`);
    item = next;
    status.textContent = flagged ? `${reviewed} of ${flagged} flagged predictions reviewed` :
      "No flagged predictions for this batch. Run detection and QA to populate the queue.";
    if (!item && flagged) status.textContent += ". Queue complete.";
    el("review").hidden = true;
    if (!item) return;
    el("frame").style.setProperty("--ratio", item.width / item.height);
    el("photo").src = `/api/image/${item.image_id}`;
    el("category").textContent = names[item.cls];
    el("confidence").textContent = `Model confidence ${(100 * item.confidence).toFixed(1)}%`;
    el("reasons").replaceChildren(...item.reasons.map(reason => {
      const li = document.createElement("li");
      li.textContent = reason;
      return li;
    }));
    el("replacement").replaceChildren(new Option("Choose a class", ""),
      ...names.flatMap((name, index) => index === item.cls ? [] : [new Option(name, index)]));
    await el("photo").decode();
    draw();
    el("review").hidden = false;
  } catch (error) {
    el("review").hidden = true;
    status.textContent = error.message;
  } finally {
    setLoading(false);
  }
}

async function save(decision, replacement = null) {
  if (!item || loading) return;
  setLoading(true);
  try {
    await json(`/api/review/${item.id}`, {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({decision, replacement}),
    });
    await load();
  } catch (error) {
    status.textContent = `Review could not be saved. ${error.message}`;
  } finally {
    setLoading(false);
  }
}

el("alternate").addEventListener("change", draw);
el("split").addEventListener("change", load);
el("scope").addEventListener("change", load);
el("accept").addEventListener("click", () => save("accept"));
el("reject").addEventListener("click", () => save("reject"));
el("relabel").addEventListener("submit", event => {
  event.preventDefault();
  save("relabel", Number(el("replacement").value));
});
load();
