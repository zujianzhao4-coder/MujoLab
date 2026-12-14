/* Robotera MuJoCo Console — ES Module 主入口
   透传 ?v=<asset_version> 防止 WKWebView 缓存，并协调 5 大视图与 21 模型库抽屉。 */

const V = new URL(import.meta.url).search;

const [
  coreMod,
  modelsMod,
  studioMod,
  nlMod,
  arenaMod,
  policyMod,
  handMod,
  motionMod,
  cloudMod,
] = await Promise.all([
  import('./js/core.js' + V),
  import('./js/models.js' + V),
  import('./js/studio.js' + V),
  import('./js/nl.js' + V),
  import('./js/arena.js' + V),
  import('./js/policy.js' + V),
  import('./js/hand.js' + V),
  import('./js/motion.js' + V),
  import('./js/cloud.js' + V),
]);

const { $, api, app, setChip, initOverlays } = coreMod;
const { initModels, loadModels } = modelsMod;
const { sim, initStudio, loadSimState, connectSimWs, disconnectSimWs, syncSimModelOptions } = studioMod;
const { initNl } = nlMod;
const { initArena, onArenaEnter, onArenaLeave, syncArenaModels, syncArenaMotions } = arenaMod;
const { initPolicy, onPolicyEnter, onPolicyLeave } = policyMod;
const { initHand, onHandEnter, onHandLeave } = handMod;
const { initMotion, onMotionEnter, syncMotionModels } = motionMod;
const { initCloud } = cloudMod;

function setView(name) {
  if (!name) return;
  app.activeView = name;

  document.querySelectorAll('#nav .nav-btn[data-view]').forEach((b) => {
    const on = b.dataset.view === name;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  });

  document.querySelectorAll('.view').forEach((v) => {
    v.classList.toggle('is-active', v.dataset.view === name);
  });

  const content = $('content');
  if (content) content.scrollTop = 0;

  if (name === 'studio') {
    connectSimWs();
    if (!sim.state) loadSimState();
  } else {
    disconnectSimWs();
  }

  if (name === 'arena') onArenaEnter();
  else onArenaLeave();

  if (name === 'policy') onPolicyEnter();
  else onPolicyLeave();

  if (name === 'hand') onHandEnter();
  else onHandLeave();

  if (name === 'motion') onMotionEnter();
}

async function pollHealth() {
  try {
    const h = await api('/api/health');
    const children = Array.isArray(h.children) ? h.children.filter((c) => c.alive).length : 0;
    setChip('chip-health', 'chip-health-text', 'dot-ok',
      '服务正常 · ' + (h.details && h.details.mujoco ? 'MuJoCo ' + h.details.mujoco : '就绪'));
    setChip('chip-procs', 'chip-procs-text', children > 0 ? 'dot-live' : 'dot-idle',
      '3D 窗口 ' + children);
  } catch (err) {
    setChip('chip-health', 'chip-health-text', 'dot-err', '后端离线');
    setChip('chip-procs', 'chip-procs-text', 'dot-idle', '3D 窗口 0');
  }
}

app.setView = setView;
app.refreshHealth = pollHealth;
app.onModelsChanged = () => {
  syncSimModelOptions();
  syncArenaModels();
  syncMotionModels();
};
app.onMotionsChanged = (list) => {
  syncArenaMotions(list);
  if (sim.state) loadSimState();
};

document.querySelectorAll('#nav .nav-btn[data-view]').forEach((b) => {
  b.addEventListener('click', () => setView(b.dataset.view));
});

initOverlays();
initModels();
initStudio();
initNl();
initArena();
initPolicy();
initHand();
initMotion();
initCloud();

setView('studio');
loadSimState();
loadModels();
pollHealth();
setInterval(pollHealth, 8000);
