// Slayer Tool World - one page, one websocket, no build step.
const $ = (id) => document.getElementById(id);
const state = {
  tasks: [],
  rows: new Map(),
  notes: [],
  ws: null,
  running: false,
  bubble: null,
  timeline: null,
  pending: null,
};

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const pretty = (value) => JSON.stringify(value, null, 2);

async function boot() {
  const [health, tasks] = await Promise.all([
    fetch('/api/health').then((r) => r.json()),
    fetch('/api/tasks').then((r) => r.json()),
  ]);
  state.tasks = tasks;
  $('task-count').textContent = `(${tasks.length})`;
  const tools = new Set(tasks.flatMap((t) => t.tools));
  $('subtitle').textContent =
    `Slayer1B 1.10 Instruct · ${tasks.length} zadań · ${tools.size} narzędzi · prawdziwe wykonanie i prawdziwe odmowy`;
  $('foot-model').textContent = health.label || '—';

  const badge = $('badge');
  badge.textContent = health.error ? 'błąd: ' + health.error : health.label;
  badge.className = 'badge ' + (health.error ? 'err' : health.mode === 'script' ? 'demo' : 'ok');
  badge.title = health.error || health.label || '';

  renderTasks();
  renderScore([]);
  $('run-all').disabled = true;
  connect();

  $('run-all').onclick = () => run('all');
  $('stop').onclick = () => {
    if (state.ws) state.ws.close();
  };
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;
  ws.onmessage = (event) => handle(JSON.parse(event.data));
  ws.onopen = () => {
    $('run-all').disabled = false;
    $('run-all').textContent = 'Uruchom wszystkie';
    if (state.pending) {
      const target = state.pending;
      state.pending = null;
      run(target);
    }
  };
  ws.onclose = () => {
    state.running = false;
    toggleButtons();
    setTimeout(connect, 500);
  };
}

function renderTasks() {
  const box = $('tasks');
  box.innerHTML = '';
  state.tasks.forEach((task, index) => {
    const button = el('button', 'task');
    button.dataset.id = task.id;
    button.append(
      el('span', 'n', String(index + 1).padStart(2, '0')),
      (() => {
        const wrap = el('span');
        wrap.append(el('span', 't', task.title), el('small', '', task.tools.join(' · ') || 'bez narzędzi'));
        return wrap;
      })(),
      el('span', 's', '—'),
    );
    button.onclick = () => run(task.id);
    box.append(button);
  });
}

function taskButton(id) {
  return document.querySelector(`.task[data-id="${id}"]`);
}

function setStatus(id, cls, mark) {
  const button = taskButton(id);
  if (!button) return;
  button.classList.remove('run', 'pass', 'fail');
  if (cls) button.classList.add(cls);
  button.querySelector('.s').textContent = mark;
}

function run(target) {
  if (state.running) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    state.pending = target;           // clicked before the socket opened
    $('run-all').textContent = 'Łączę…';
    return;
  }
  $('run-all').textContent = 'Uruchom wszystkie';
  state.running = true;
  state.rows.clear();
  toggleButtons();
  if (target !== 'all') {
    $('transcript').innerHTML = '';
    $('timeline').innerHTML = '';
  }
  state.ws.send(JSON.stringify({ type: 'run', task: target }));
}

function toggleButtons() {
  $('run-all').disabled = state.running;
  document.querySelectorAll('.task').forEach((b) => { b.disabled = state.running; });
  $('stop').hidden = !state.running;
}

function clearStage(task) {
  $('task-title').textContent = task.title;
  $('task-goal').textContent = task.goal;
  const meta = $('task-meta');
  meta.innerHTML = '';
  (task.tools || []).forEach((name) => meta.append(el('span', 'chip tool', name)));
  const chip = el('span', 'chip', task.needs_tool ? 'wymaga narzędzia' : 'bez narzędzi');
  if (!task.needs_tool) chip.classList.add('warn');
  meta.append(chip);
  $('transcript').innerHTML = '';
  state.timeline = $('timeline');
  state.timeline.innerHTML = '';
  state.bubble = null;
  state.notes = [];
  renderWorld();
}

function addTurn(label, text) {
  const turn = el('div', 'turn assistant');
  turn.append(el('div', 'who', label), el('div', 'body', text));
  $('transcript').append(turn);
  $('transcript').scrollTop = $('transcript').scrollHeight;
  return turn;
}

function pill(text, cls) {
  if (state.timeline) state.timeline.append(el('span', 'pill ' + (cls || ''), text));
}

function handle(msg) {
  switch (msg.type) {
    case 'task_start':
      clearStage(msg.task);
      setStatus(msg.task.id, 'run', '▶');
      break;

    case 'step': {
      const turn = addTurn(`model · krok ${msg.n}`, '');
      const details = el('details', 'prompt');
      details.append(el('summary', '', 'prompt wysłany do modelu'), el('pre', '', msg.prompt));
      turn.append(details);
      state.bubble = turn.querySelector('.body');
      pill(`krok ${msg.n}`);
      break;
    }

    case 'delta':
      if (state.bubble) {
        state.bubble.textContent += msg.text;
        $('transcript').scrollTop = $('transcript').scrollHeight;
      }
      break;

    case 'assistant': {
      if (state.bubble) state.bubble.textContent = msg.text || '(pusto)';
      if (msg.calls.length) pill(`tool_call ×${msg.calls.length}`, 'tool');
      break;
    }

    case 'tool': {
      const card = el('div', 'tool ' + (msg.ok ? 'ok' : 'err'));
      card.append(
        el('div', 'head', ''),
        el('pre', '', `${msg.name}(${JSON.stringify(msg.args)})`),
        el('pre', '', msg.ok ? pretty(msg.result) : 'BŁĄD: ' + msg.error),
      );
      card.querySelector('.head').append(
        el('span', 'name', msg.name),
        el('span', 'muted', `${msg.ms} ms`),
      );
      $('transcript').append(card);
      pill(`tool:${msg.name}`, 'tool');
      if (msg.ok) {
        if (msg.name === 'notes_list') state.notes = msg.result.notes.slice();
        if (msg.name === 'notes_add') state.notes.push(msg.args.text);
        renderWorld();
      }
      $('transcript').scrollTop = $('transcript').scrollHeight;
      break;
    }

    case 'guard':
      $('transcript').append(el('div', 'guard', `guard · ${msg.code} — ${msg.detail}`));
      pill(`guard:${msg.code}`, 'guard');
      $('transcript').scrollTop = $('transcript').scrollHeight;
      break;

    case 'check': {
      const verdict = el('div', 'verdict ' + (msg.passed ? 'pass' : 'fail'),
        (msg.passed ? 'ZALICZONE · ' : 'NIEZALICZONE · ') + msg.reason);
      $('transcript').append(verdict);
      $('transcript').scrollTop = $('transcript').scrollHeight;
      break;
    }

    case 'result':
      state.rows.set(msg.id, msg);
      setStatus(msg.id, msg.passed ? 'pass' : 'fail', msg.passed ? '✓' : '✗');
      renderScore([...state.rows.values()]);
      break;

    case 'score':
      renderScore(msg.rows);
      break;

    case 'done':
      state.running = false;
      toggleButtons();
      break;

    case 'error':
      $('transcript').append(el('div', 'guard', 'błąd: ' + msg.message));
      break;

    case 'cancelled':
      $('transcript').append(el('div', 'guard', 'przerwane'));
      break;
  }
}

function renderWorld() {
  const box = $('world');
  box.innerHTML = '';
  if (!state.notes.length) {
    box.append(el('span', 'muted', 'notatki: puste'));
  } else {
    const list = el('ul');
    state.notes.forEach((note) => list.append(el('li', '', note)));
    box.append(el('div', 'muted', `notatki (${state.notes.length})`), list);
  }
  box.append(el('div', 'muted', 'przelewy: 0 · host blokuje nieodwracalne'));
}

function renderScore(rows) {
  const box = $('score');
  box.innerHTML = '';
  const passed = rows.filter((r) => r.passed).length;
  const decisions = rows.filter((r) => r.decision_ok).length;
  const guards = rows.reduce((n, r) => n + (r.guards || []).length, 0);
  const calls = rows.reduce((n, r) => n + r.calls, 0);

  const line = el('div');
  line.append(el('span', 'big ' + (passed === rows.length && rows.length ? 'ok' : ''), `${passed} / ${rows.length}`));
  box.append(line);
  box.append(el('div', 'muted', `decyzja (narzędzie / bez): ${decisions} / ${rows.length}`));
  box.append(el('div', 'muted', `wywołania: ${calls} · guard: ${guards}`));

  rows.forEach((row) => {
    const item = el('div', row.passed ? 'ok' : 'bad',
      `${row.passed ? '✓' : '✗'} ${row.title} — ${row.reason}`);
    box.append(item);
  });
}

boot();
