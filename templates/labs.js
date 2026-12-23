// Labs: the student describes what they want to practice and Recall builds it.
// Server side: labs.py. Answers never reach this file until a step is solved or revealed.

const LAB_EXAMPLES = [
  'Unit conversions for chemistry, including ones that take two steps',
  'Reading Python list slices, with tricky negative steps',
  'When to use a t-test, a chi-square test or a correlation',
  'Spanish past tenses: when to use preterite or imperfect',
];

const lab = { id: null, view: null, prob: null, step: 0, states: [], chat: [], finished: false, mode: 'guided' };
try { if (localStorage.getItem('recall.labMode') === 'challenge') lab.mode = 'challenge'; } catch (e) {}

function labPost(path, body) { return api(path, { method: 'POST', body: JSON.stringify(body || {}) }); }
function labUrl(path) { return `/api/labs/${lab.id}${path || ''}`; }
function labProblemUrl(path) { return labUrl(`/problems/${lab.prob.id}${path || ''}`); }

// Runs a slow request under the busy overlay. Returns the result, or null after showing the error.
async function labWork(message, run) {
  const done = recallBusy(message);
  const watch = setInterval(async () => {
    try {
      const { text } = await api('/api/lab-progress');
      const line = document.querySelector('.recall-busy-step');
      if (line) line.textContent = text;
    } catch (e) { /* the build itself reports problems */ }
  }, 2000);
  try {
    const result = await run();
    if (result.error) { showToast(result.error, 'error'); return null; }
    return result;
  } catch (e) {
    showToast('Something went wrong. Try again.', 'error');
    return null;
  } finally { clearInterval(watch); done(); }
}

// ---------------- all labs ----------------
async function renderLabs() {
  navEnter('labs', () => renderLabs());
  setActiveNav('labs');
  const labs = (await api('/api/labs')).labs || [];
  const rows = labs.map(l => `
    <div class="walkthrough-topic-row" role="button" tabindex="0" onclick="openLab('${l.id}')" onkeydown="if (event.key === 'Enter') openLab('${l.id}')">
      <div style="min-width: 0;">
        <div class="walkthrough-topic-title">${escapeHtml(l.title)}</div>
        <div class="walkthrough-topic-meta">${plural(l.topics, 'topic')}, ${plural(l.problems, 'problem')}${l.material_title ? ` · from ${escapeHtml(l.material_title)}` : ''}</div>
      </div>
      <span class="walkthrough-topic-badge ${l.done === l.problems ? 'complete' : l.done ? 'progress' : 'new'}">${l.done} / ${l.problems} done</span>
    </div>`).join('');
  document.getElementById('main').innerHTML = `
    <div class="detail-layout">
      <div class="page-header">
        <div><div class="page-title">Labs</div><div class="page-subtitle">Step-by-step practice for anything you ask for</div></div>
        <button class="btn btn-primary" onclick="openLabBuilder()">${ICONS.plus}Build a lab</button>
      </div>
      ${rows || `<div class="empty-state">
        <div class="title">No labs yet</div>
        <div class="desc">Say what you want to practice and Recall builds problems for it, broken into steps with hints.</div>
      </div>`}
    </div>`;
}

// ---------------- ask for a lab ----------------
async function openLabBuilder() {
  navEnter('lab-new', () => openLabBuilder());
  setActiveNav('labs');
  const materials = (await api('/api/materials')).materials || [];
  document.getElementById('main').innerHTML = `
    <div class="detail-layout">
      <div class="page-header">
        <div><div class="page-title">Build a lab</div><div class="page-subtitle">Tell Recall what to make. It writes the problems and checks the answers.</div></div>
        <button class="btn btn-ghost" onclick="goBack(renderLabs)">Cancel</button>
      </div>
      <div class="review-card">
        <label class="review-field-label" for="labRequest">What do you want to practice?</label>
        <textarea class="review-textarea" id="labRequest" maxlength="2000" style="min-height: 120px; width: 100%;" placeholder="The topic, what you find hard, and how difficult it should be."></textarea>
        <div class="lab-examples">${LAB_EXAMPLES.map((x, i) => `<button type="button" class="lab-chip" onclick="labUseExample(${i})">${escapeHtml(x)}</button>`).join('')}</div>
        ${materials.length ? `
          <label class="review-field-label" for="labMaterial" style="margin-top: 18px;">Follow one of your materials (optional)</label>
          <select class="review-select" id="labMaterial" style="width: auto; min-width: 260px; max-width: 100%;">
            <option value="">No, just use my description</option>
            ${materials.map(m => `<option value="${escapeAttr(m.id)}">${escapeHtml(m.title)}</option>`).join('')}
          </select>
          <div class="field-hint" style="margin-top: 6px;">The lab uses its topics and notation, with new problems.</div>` : ''}
        <div style="margin-top: 20px;"><button class="btn btn-primary" onclick="submitLab()">Build it</button></div>
      </div>
    </div>`;
  document.getElementById('labRequest').focus();
}

function labUseExample(i) {
  const box = document.getElementById('labRequest');
  box.value = LAB_EXAMPLES[i];
  box.focus();
}

async function submitLab() {
  const request = document.getElementById('labRequest').value.trim();
  const material = document.getElementById('labMaterial');
  if (!request) { showToast('Describe what you want to practice first', 'error'); return; }
  const made = await labWork('Building your lab…', () => labPost('/api/labs', { request, material_id: material ? material.value : '' }));
  if (made) { navReset(); navEnter('labs', () => renderLabs()); openLab(made.id); }
}

// ---------------- one lab ----------------
async function openLab(id) {
  const view = await api(`/api/labs/${id}`);
  if (view.error) { showToast(view.error, 'error'); renderLabs(); return; }
  navEnter('lab:' + id, () => openLab(id));
  setActiveNav('labs');
  lab.id = id;
  lab.view = view;
  const topics = view.topic_list.map(t => `
    <section class="lab-topic">
      <div class="lab-topic-head">
        <h2>${escapeHtml(t.name)}</h2>
        <button class="btn btn-ghost" onclick="moreLabProblems('${t.id}')">More problems</button>
      </div>
      ${t.idea ? `<p class="lab-idea">${escapeHtml(t.idea)}</p>` : ''}
      ${t.problems.map(p => `
        <div class="walkthrough-topic-row" role="button" tabindex="0" onclick="openLabProblem('${p.id}')" onkeydown="if (event.key === 'Enter') openLabProblem('${p.id}')">
          <div style="min-width: 0;">
            <div class="walkthrough-topic-title">${escapeHtml(p.title)}</div>
            <div class="walkthrough-topic-meta">${plural(p.steps, 'step')}</div>
          </div>
          ${labBadge(p.progress)}
        </div>`).join('')}
    </section>`).join('');
  document.getElementById('main').innerHTML = `
    <div class="detail-layout">
      <div class="page-header">
        <div><div class="page-title">${escapeHtml(view.title)}</div><div class="page-subtitle">${view.done} of ${plural(view.problems, 'problem')} done</div></div>
        <div class="header-btn-group">
          <button class="btn btn-ghost" onclick="deleteLab()">Delete</button>
          <button class="btn btn-ghost" onclick="goBack(renderLabs)">Back</button>
        </div>
      </div>
      <div class="lab-modes" role="group" aria-label="Mode">
        <button class="lab-chip ${lab.mode === 'guided' ? 'on' : ''}" aria-pressed="${lab.mode === 'guided'}" onclick="setLabMode('guided')">Guided</button>
        <button class="lab-chip ${lab.mode === 'challenge' ? 'on' : ''}" aria-pressed="${lab.mode === 'challenge'}" onclick="setLabMode('challenge')">Challenge</button>
        <span class="field-hint">${lab.mode === 'guided' ? 'One step at a time, with hints.' : 'Just the problem and the final answer.'}</span>
      </div>
      ${topics}
      <div class="review-card" style="margin-top: 26px;">
        <label class="review-field-label" for="labAdd">Add to this lab</label>
        <div class="lab-ask-row">
          <input class="review-input" id="labAdd" maxlength="2000" placeholder="For example: harder ones, or a new topic" onkeydown="if (event.key === 'Enter') addToLab()">
          <button class="btn btn-tint" onclick="addToLab()">Add</button>
        </div>
      </div>
    </div>`;
}

function labBadge(progress) {
  if (progress.challenge) return '<span class="walkthrough-topic-badge complete">Solved in Challenge</span>';
  if (progress.guided === 'clean') return '<span class="walkthrough-topic-badge complete">Solved</span>';
  if (progress.guided === 'helped') return '<span class="walkthrough-topic-badge progress">Solved with help</span>';
  return '<span class="walkthrough-topic-badge new">Not tried</span>';
}

function setLabMode(mode) {
  lab.mode = mode;
  try { localStorage.setItem('recall.labMode', mode); } catch (e) {}
  openLab(lab.id);
}

async function moreLabProblems(topicId) {
  if (await labWork('Writing new problems…', () => labPost(labUrl(`/topics/${topicId}/more`)))) openLab(lab.id);
}

async function addToLab() {
  const request = document.getElementById('labAdd').value.trim();
  if (!request) { showToast('Say what to add first', 'error'); return; }
  if (await labWork('Adding to your lab…', () => labPost(labUrl('/topics'), { request }))) openLab(lab.id);
}

async function deleteLab() {
  if (!(await styledConfirm('Delete this lab?', `"${lab.view.title}" and your progress in it will be gone.`, { danger: true, confirmLabel: 'Delete' }))) return;
  await api(labUrl(), { method: 'DELETE' });
  navReset();
  renderLabs();
}

// ---------------- one problem ----------------
async function openLabProblem(id) {
  const prob = await api(labUrl(`/problems/${id}`));
  if (prob.error) { showToast(prob.error, 'error'); return; }
  const labId = lab.id;
  navEnter('lab-problem:' + id, () => { lab.id = labId; return openLabProblem(id); });
  lab.prob = prob;
  lab.step = lab.mode === 'challenge' ? prob.steps.length - 1 : 0;
  lab.states = prob.steps.map(() => ({ given: '', wrong: [], miss: false, hint: '', answer: null, why: '', revealed: false }));
  lab.chat = [];
  lab.finished = false;
  lab.solution = [];
  renderLabProblem();
}

function renderLabProblem() {
  const p = lab.prob;
  const challenge = lab.mode === 'challenge';
  const steps = p.steps.map((s, i) => (challenge ? i === lab.step : i <= lab.step) ? labStepHTML(s, i) : '').join('');
  document.getElementById('main').innerHTML = `
    <div class="detail-layout">
      <div class="page-header">
        <div><div class="page-title">${escapeHtml(p.title)}</div><div class="page-subtitle">${escapeHtml(p.topic)}${challenge ? ' · Challenge' : ` · Step ${Math.min(lab.step + 1, p.steps.length)} of ${p.steps.length}`}</div></div>
        <button class="btn btn-ghost" onclick="openLab(lab.id)">Back to lab</button>
      </div>
      <div class="review-card">
        <div class="lab-prompt">${escapeHtml(p.prompt)}</div>
        ${p.code ? `<pre class="lab-code">${escapeHtml(p.code)}</pre>` : ''}
        ${p.idea && !challenge ? `<details class="lab-details"><summary>The idea</summary><p>${escapeHtml(p.idea)}</p></details>` : ''}
      </div>
      ${steps}
      ${lab.finished ? labFinishHTML() : ''}
      <details class="review-card lab-details" id="labTutor" ${lab.chat.length ? 'open' : ''}>
        <summary>Ask about this problem</summary>
        <div id="labChat" aria-live="polite">${lab.chat.map(m => `<div class="lab-msg ${m.role}">${escapeHtml(m.text)}</div>`).join('')}</div>
        <div class="lab-ask-row">
          <input class="review-input" id="labQuestion" aria-label="Your question" maxlength="2000" placeholder="Why does this step work?" onkeydown="if (event.key === 'Enter') askLabTutor()">
          <button class="btn btn-tint" id="labAskBtn" onclick="askLabTutor()">Ask</button>
        </div>
      </details>
    </div>`;
  const input = document.getElementById('labInput');
  if (input) input.focus();
}

function labStepHTML(s, i) {
  const st = lab.states[i];
  const done = st.answer !== null;
  let body;
  if (done) {
    body = `<div class="lab-answer ${st.revealed ? 'shown' : ''}">${escapeHtml(st.answer)}</div>${st.why ? `<p class="lab-why">${escapeHtml(st.why)}</p>` : ''}`;
  } else if (s.type === 'choice') {
    body = `<div class="lab-options">${s.options.map((o, k) => `<button class="lab-option" ${st.wrong.includes(k) ? 'disabled' : ''} onclick="checkLabStep(${i}, ${k})">${escapeHtml(o)}</button>`).join('')}</div>`;
  } else {
    body = `<div class="lab-ask-row">
      <input class="review-input" id="labInput" aria-label="Your answer" autocomplete="off" spellcheck="false" value="${escapeAttr(st.given)}" onkeydown="if (event.key === 'Enter') checkLabStep(${i})">
      ${s.unit ? `<span class="lab-unit">${escapeHtml(s.unit)}</span>` : ''}
      <button class="btn btn-primary" onclick="checkLabStep(${i})">Check</button>
    </div>`;
  }
  const help = done ? '' : `
    ${st.miss ? '<div class="lab-miss" role="status">Not quite. Try again.</div>' : ''}
    ${st.hint ? `<p class="lab-hint">${escapeHtml(st.hint)}</p>` : ''}
    <div class="lab-help">
      ${lab.mode === 'guided' && s.has_hint && !st.hint ? `<button class="btn btn-ghost" onclick="hintLabStep(${i})">Hint</button>` : ''}
      ${lab.mode === 'guided' || st.miss ? `<button class="btn btn-ghost" onclick="revealLabStep(${i})">Show answer</button>` : ''}
    </div>`;
  return `<div class="review-card lab-step ${done ? 'done' : ''}">
    <div class="lab-step-ask">${lab.mode === 'guided' ? `<span class="lab-num">${i + 1}</span>` : ''}<span>${escapeHtml(s.ask)}</span></div>${body}${help}</div>`;
}

async function checkLabStep(i, choice) {
  const st = lab.states[i];
  const input = document.getElementById('labInput');
  const given = choice === undefined ? input.value.trim() : choice;
  if (given === '') return;
  if (choice === undefined) st.given = given;
  const result = await labPost(labProblemUrl('/check'), { step: i, given });
  if (result.error) { showToast(result.error, 'error'); return; }
  if (result.correct) { finishLabStep(st, result); return; }
  st.miss = true;
  if (choice !== undefined) st.wrong.push(choice);
  renderLabProblem();
}

async function hintLabStep(i) {
  const result = await labPost(labProblemUrl('/hint'), { step: i });
  if (result.error) { showToast(result.error, 'error'); return; }
  lab.states[i].hint = result.hint;
  renderLabProblem();
}

async function revealLabStep(i) {
  const result = await labPost(labProblemUrl('/reveal'), { step: i });
  if (result.error) { showToast(result.error, 'error'); return; }
  lab.states[i].revealed = true;
  finishLabStep(lab.states[i], result);
}

async function finishLabStep(st, result) {
  st.answer = result.answer;
  st.why = result.why;
  if (lab.step < lab.prob.steps.length - 1) { lab.step++; renderLabProblem(); return; }
  const revealed = lab.states.some(s => s.revealed);
  const helped = lab.states.some(s => s.revealed || s.hint || s.miss);
  // Seeing the final answer in Challenge isn't solving it, so it isn't recorded.
  const solved = lab.mode === 'guided' || !revealed;
  const end = await labPost(labProblemUrl('/finish'), { mode: lab.mode, helped, solved });
  lab.finished = true;
  lab.solution = end.solution || [];
  renderLabProblem();
}

function labFinishHTML() {
  const flat = lab.view.topic_list.flatMap(t => t.problems);
  const next = flat[flat.findIndex(p => p.id === lab.prob.id) + 1];
  return `<div class="review-card">
    <div class="review-field-label">Worked solution</div>
    <ol class="lab-solution">${lab.solution.map(l => `<li>${escapeHtml(l)}</li>`).join('')}</ol>
    <div class="lab-help">
      ${next ? `<button class="btn btn-primary" onclick="openLabProblem('${next.id}')">Next problem</button>` : ''}
      <button class="btn btn-ghost" onclick="openLabProblem('${lab.prob.id}')">Try it again</button>
      <button class="btn btn-ghost" onclick="openLab(lab.id)">Back to lab</button>
    </div>
  </div>`;
}

async function askLabTutor() {
  const box = document.getElementById('labQuestion');
  const question = box.value.trim();
  if (!question) return;
  const problemId = lab.prob.id;
  const history = lab.chat.slice();
  document.getElementById('labAskBtn').disabled = true;
  lab.chat.push({ role: 'user', text: question });
  document.getElementById('labChat').insertAdjacentHTML('beforeend', `<div class="lab-msg user">${escapeHtml(question)}</div><div class="lab-msg wait">Thinking…</div>`);
  box.value = '';
  let text;
  try {
    const result = await labPost(labProblemUrl('/ask'), { question, history, step: lab.step, given: lab.states[lab.step].given });
    text = result.answer || result.error;
  } catch (e) { text = 'Something went wrong. Try again.'; }
  if (!lab.prob || lab.prob.id !== problemId) return;
  lab.chat.push({ role: 'tutor', text });
  const chat = document.getElementById('labChat');
  if (!chat) return;
  // Only the chat is redrawn, so an answer being typed above isn't lost.
  chat.innerHTML = lab.chat.map(m => `<div class="lab-msg ${m.role}">${escapeHtml(m.text)}</div>`).join('');
  document.getElementById('labAskBtn').disabled = false;
}
