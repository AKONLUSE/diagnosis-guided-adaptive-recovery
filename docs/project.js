const repository = repositoryForPage();

if (repository) {
  document.querySelectorAll("[data-repo-link]").forEach((link) => {
    link.href = repository;
  });
  document.querySelectorAll("[data-hosted-source]").forEach((link) => {
    link.href = repository + "/tree/main/code/" + link.dataset.hostedSource;
  });
}

if (window.recoveryDemos && document.getElementById("demo-video")) {
  initializeDemos(window.recoveryDemos);
}

function repositoryForPage() {
  const name = location.hostname.match(/^([a-z0-9-]+)\.github\.io$/i);
  const folder = location.pathname.split("/").filter(Boolean)[0];
  if (name && folder && !folder.includes(".")) {
    return "https://github.com/" + name[1] + "/" + encodeURIComponent(folder);
  }
  return null;
}

function initializeDemos(demos) {
  const player = document.getElementById("demo-video");
  const list = document.getElementById("demo-list");
  const outcomes = document.getElementById("active-outcomes");
  const videoFile = document.getElementById("video-file");
  const title = document.getElementById("active-title");
  const caption = document.getElementById("active-caption");
  const source = document.getElementById("active-source");
  let active;

  function select(demo) {
    if (active === demo.id) return;
    active = demo.id;
    const media = "media/" + demo.id;
    const selectedSource = media + ".mp4";
    if (player.getAttribute("src") !== selectedSource) {
      player.pause();
      player.poster = media + ".webp";
      player.src = selectedSource;
    }
    player.setAttribute("aria-label", demo.task + ". " + demo.title);
    videoFile.href = selectedSource;
    title.textContent = demo.title;
    caption.textContent = demo.caption;
    outcomes.hidden = !demo.outcomes;
    if (demo.outcomes) {
      document.getElementById("outcome-original").textContent = demo.outcomes[0];
      document.getElementById("outcome-adaptive").textContent = demo.outcomes[1];
    }
    source.textContent = demo.rounds
      ? "Real-robot rounds " + demo.rounds.join(" and ") + ". Playback rate is shown on screen."
      : "The two recordings play at the same rate within each comparison.";
    list.querySelectorAll("button").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.demo === active));
    });
  }

  for (const demo of demos) {
    const button = document.createElement("button");
    const thumbnail = document.createElement("img");
    const labels = document.createElement("span");
    const name = document.createElement("strong");
    const duration = document.createElement("small");
    button.type = "button";
    button.className = "demo-option";
    button.dataset.demo = demo.id;
    thumbnail.src = "media/" + demo.id + ".webp";
    thumbnail.alt = "";
    thumbnail.loading = "lazy";
    thumbnail.width = 72;
    thumbnail.height = 36;
    name.textContent = demo.title;
    duration.textContent = formatDuration(demo.duration);
    labels.append(name, duration);
    button.append(thumbnail, labels);
    button.addEventListener("click", () => {
      select(demo);
      history.replaceState(null, "", "#" + demo.id);
    });
    list.append(button);
  }

  function selectFromLocation(scroll) {
    const demo = demos.find((item) => "#" + item.id === location.hash);
    if (!demo) return false;
    select(demo);
    if (scroll) document.getElementById("demos").scrollIntoView();
    return true;
  }

  window.addEventListener("hashchange", () => selectFromLocation(true));
  if (!selectFromLocation(true)) select(demos[0]);
}

function formatDuration(seconds) {
  const duration = Math.round(seconds);
  return Math.floor(duration / 60) + ":" + String(duration % 60).padStart(2, "0");
}
