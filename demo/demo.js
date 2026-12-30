// Lets the page run on GitHub Pages: replays the answers of the last evaluation run (evals/report.json).
const recorded = fetch("report.json").then(r => r.json()).then(report => report.answers.rows);
const findRow = async question => (await recorded).find(row => row.question.toLowerCase() === question.trim().toLowerCase());
window.fetch = async (url, { body }) => {
  await new Promise(r => setTimeout(r, 900));
  return new Response(JSON.stringify(await findRow(JSON.parse(body).question)));
};

const checked = new WeakSet();
// a new question needs the model: say so, and let only the recorded ones reach the page's own handler
document.addEventListener("submit", async e => {
  if (checked.has(e)) return;
  e.preventDefault(); e.stopPropagation();
  const typed = document.querySelector("#ask input").value;
  if (await findRow(typed)) {
    const again = new SubmitEvent("submit", { bubbles: true, cancelable: true });
    checked.add(again);
    return document.querySelector("#ask").dispatchEvent(again);
  }
  const h = document.createElement("h2"), p = document.createElement("p");
  h.textContent = typed; p.className = "empty";
  p.textContent = "A new question needs the model, which runs on a computer. This demo holds 15 recorded questions: pick any of the ones above.";
  document.querySelector("#left").replaceChildren(h, p);
  document.querySelector("#right").replaceChildren();
}, true);

addEventListener("DOMContentLoaded", async () => {
  document.body.insertAdjacentHTML("afterbegin",
    `<p style="margin:-26px calc(-1 * max(3vw,14px)) 22px;padding:9px max(3vw,14px);background:#0e2b25;color:#fff;font-size:15px">Browser demo with answers recorded from the real agents and a local model.
    <a href="https://github.com/LucasBetioli123/open-book-tutor" style="color:#dcff5a;font-weight:600">See the code</a></p>`);
  const shown = [...document.querySelectorAll("#try button")].map(b => b.textContent);
  for (const { question } of await recorded) if (!shown.includes(question)) {
    const b = document.createElement("button");
    b.textContent = question;
    b.onclick = () => { document.querySelector("#ask input").value = question; document.querySelector("#ask").requestSubmit(); };
    document.querySelector("#try").append(b);
  }
});
