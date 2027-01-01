import { loadJSON } from "./api.js";

const nav = document.querySelector("#nav");
const app = document.querySelector("#app");
const FADE_MS = 160;

// Tab icons, shown in the bottom bar on phones. A project without one just shows its title.
const ICONS = {
  "match-predictor": "M3 5h18v14H3zM12 5v14M12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z",
  results: "M4 12.5l5 5L20 6.5",
  "league-table": "M4 6h16M4 12h16M4 18h16",
  season: "M5 20v-5M12 20V10M19 20V4",
  ratings: "M3 17l6-6 4 3 8-9",
};

function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[id]);
  svg.append(path);
  return svg;
}

const indicator = document.createElement("span");
indicator.className = "nav-indicator";

let latest = 0;          // identifies the newest request, so a slow older one can't overwrite it
let shown = false;       // has a real view been drawn yet?
let currentId = null;

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// A plain-language error with a retry button; the technical detail goes to the console.
function showError(message, retry) {
  const box = document.createElement("div");
  box.className = "notice";
  box.setAttribute("role", "alert");
  const text = document.createElement("p");
  text.textContent = message;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "retry";
  button.textContent = "Try again";
  button.addEventListener("click", retry);
  box.append(text, button);
  app.replaceChildren(box);
}

function placeIndicator() {
  const active = nav.querySelector("a.active");
  if (!active) return;
  indicator.style.setProperty("--x", `${active.offsetLeft}px`);
  indicator.style.setProperty("--w", `${active.offsetWidth}px`);
}

async function showProject(project) {
  const ticket = ++latest;
  const wasShown = shown;

  if (wasShown) app.classList.add("leaving");
  else app.textContent = "Loading…";
  app.setAttribute("aria-busy", "true");

  try {
    const [module, data] = await Promise.all([
      import(project.module),
      loadJSON(project.data),
      wasShown ? wait(FADE_MS) : Promise.resolve(),
    ]);
    if (ticket !== latest) return;

    if (typeof module.render !== "function") {
      throw new Error(`${project.module} must export a render(container, data) function`);
    }

    app.replaceChildren();
    module.render(app, data);
    shown = true;
    if (wasShown) window.scrollTo(0, 0);
  } catch (err) {
    if (ticket !== latest) return;
    console.error(err);
    showError(
      `Sorry, the ${project.title} data could not be loaded. Check your connection and try again.`,
      () => showProject(project),
    );
  } finally {
    if (ticket === latest) {
      app.classList.remove("leaving");
      app.removeAttribute("aria-busy");
    }
  }
}

function route(projects) {
  const id = location.hash.slice(1);
  const project = projects.find((p) => p.id === id) ?? projects[0];

  for (const link of nav.querySelectorAll("a")) {
    const active = link.dataset.id === project.id;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  placeIndicator();

  if (project.id === currentId && shown) return;
  currentId = project.id;
  showProject(project);
}

async function start() {
  try {
    const projects = await loadJSON("data/projects.json");
    if (projects.length === 0) {
      app.textContent = "No projects yet.";
      return;
    }

    for (const p of projects) {
      const link = document.createElement("a");
      link.href = `#${p.id}`;
      if (ICONS[p.id]) link.append(icon(p.id));
      link.append(p.title);
      link.dataset.id = p.id;
      nav.append(link);
    }
    nav.append(indicator);

    window.addEventListener("hashchange", () => route(projects));
    window.addEventListener("resize", placeIndicator);
    route(projects);

    // the font changes link widths once it loads, so measure again; then allow sliding
    document.fonts?.ready.then(placeIndicator);
    requestAnimationFrame(() => requestAnimationFrame(() => indicator.classList.add("ready")));
  } catch (err) {
    console.error(err);
    showError("Sorry, the site could not start. Check your connection and try again.", () => location.reload());
  }
}

start();
