const $ = (id) => document.getElementById(id);

const SPAM_SAMPLE =
  "CONGRATULATIONS! You have been selected to receive a FREE £1000 cash prize. " +
  "Call 09061701461 now or text WIN to claim your reward. Offer ends today!";
const HAM_SAMPLE =
  "Hi Priya, are we still meeting at 4 pm to go over the project report? " +
  "I'll bring the updated slides. Let me know if the time changes.";

const box = $("message");
const result = $("result");
const checkBtn = $("check");

function show(kind, verdict, pct, note, signals = [], all = []) {
  result.hidden = false;
  result.className = "result " + kind;
  $("verdict-text").textContent = verdict;
  $("verdict-pct").textContent = pct;
  $("verdict-note").textContent = note;
  $("meter-fill").style.width = kind === "error" ? "0" : pct.replace(/[^\d.]/g, "") + "%";

  $("signals").replaceChildren(...signals.map((w) => {
    const li = document.createElement("li");
    li.textContent = w;
    return li;
  }));
  $("signals-wrap").hidden = signals.length === 0;

  $("all-models").replaceChildren(...all.map((m) => {
    const tr = document.createElement("tr");
    const name = document.createElement("th");
    name.textContent = m.name;
    const label = document.createElement("td");
    label.className = "pill " + m.label;
    label.textContent = m.label === "spam" ? "Spam" : "Not spam";
    const pctCell = document.createElement("td");
    pctCell.textContent = m.spam_probability + "% spam";
    tr.append(name, label, pctCell);
    return tr;
  }));
  $("all-wrap").hidden = all.length === 0;
}

async function check() {
  const message = box.value.trim();
  if (!message) {
    show("error", "Nothing to check", "", "Paste an email or message first.");
    return;
  }
  checkBtn.disabled = true;
  checkBtn.textContent = "Checking…";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");

    const m = data.main;
    const pct = m.spam_probability + "% spam";
    if (m.label === "spam") {
      show("spam", "Spam", pct, "This message looks like spam. Don't click links or reply.", data.signals, data.all);
    } else {
      show("ham", "Not spam", pct, "This message looks legitimate.", [], data.all);
    }
  } catch (err) {
    show("error", "Could not check", "", err.message + " Is the server running?");
  } finally {
    checkBtn.disabled = false;
    checkBtn.textContent = "Check message";
  }
}

checkBtn.addEventListener("click", check);
$("sample-spam").addEventListener("click", () => { box.value = SPAM_SAMPLE; check(); });
$("sample-ham").addEventListener("click", () => { box.value = HAM_SAMPLE; check(); });
$("clear").addEventListener("click", () => { box.value = ""; result.hidden = true; box.focus(); });
box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) check(); });
