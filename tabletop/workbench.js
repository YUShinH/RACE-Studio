'use strict';

const byId = id => document.getElementById(id);
const records = JSON.parse(byId('trace').textContent);
const zones = {source: 'Intake', buffer: 'Buffer', target: 'Handoff'};
const centers = {source: -2.55, buffer: 0, target: 2.55};
const palette = {
  red: ['#c44e43','#a83b32','#ed7968'], blue: ['#38688d','#254e73','#649abc'],
  gray: ['#657675','#526463','#8e9f9b'], yellow: ['#ba8532','#936321','#edb554'],
  green: ['#46816a','#2c634e','#75a98c'],
};
const boxNames = {red: 'Red', blue: 'Blue', gray: 'Gray', yellow: 'Yellow', green: 'Green'};
const itemName = item => boxNames[item.split('_')[0]] || item;
const policies = {'open-loop': 'Keep plan', replan: 'Agent Replan'};
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
const statusText = {
  blocked_item: error => `${itemName(error.item)} blocked by ${error.above.map(itemName).join('、')} . `,
  destination_full: error => `${zones[error.destination]} full, Move rejected. `,
  zone_closed: error => `${zones[error.zone]} closed, Move rejected. `,
  no_route: () => 'No feasible plan, Stopped. ',
  unsatisfied_goals: () => 'Finished, Unmet goals. ',
  wrong_binding: () => 'Finished, Wrong item. ',
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function createPanel(title) {
  const root = element('article');
  const header = element('div', '', 'panel-head');
  const status = element('span', '', 'status');
  const heading = element('h2', title);
  header.append(heading, status);
  const canvas = element('canvas');
  canvas.width = 650;
  canvas.height = 330;
  canvas.setAttribute('role', 'img');
  const foot = element('div', '', 'panel-foot');
  const message = element('p');
  const goals = element('ul', '', 'goals');
  const actions = element('div', '', 'sequence');
  actions.append(element('strong', 'Remaining actions'));
  const compared = element('ol', '', 'moves');
  actions.append(compared);
  foot.append(message, goals, actions);
  root.append(header, canvas, foot);
  byId('panels').append(root);
  return {title: heading, canvas, status, message, goals, actions, compared};
}

const panels = Object.fromEntries(Object.entries(policies).map(([id, title]) => [id, createPanel(title)]));
let tick = 0;
let timer = null;
let generation = 0;

function project(angle, x, y, z) {
  const u = x * Math.cos(angle) - z * Math.sin(angle);
  const depth = x * Math.sin(angle) + z * Math.cos(angle);
  return [325 + u * 74, 211 + depth * 34 - y * 63];
}

function draw(canvas, board, angle, active) {
  const ctx = canvas.getContext('2d');
  const point = p => project(angle, ...p);
  const polygon = (points, fill, stroke) => {
    ctx.beginPath();
    points.map(point).forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) {ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke();}
  };
  const line = (points, color, width = 1) => {
    ctx.beginPath();
    points.map(point).forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  };
  const text = (value, p, size, color) => {
    ctx.font = `600 ${size}px system-ui, sans-serif`; ctx.textAlign = 'center';
    ctx.fillStyle = color; ctx.fillText(value, ...point(p));
  };
  const cuboid = (x, y, z, w, h, d, [front, side, top]) => {
    const a = x - w / 2, b = x + w / 2, c = z - d / 2, e = z + d / 2, t = y + h;
    const edge = angle >= 0 ? b : a;
    polygon([[edge,y,c],[edge,y,e],[edge,t,e],[edge,t,c]], side, '#14252544');
    polygon([[a,y,e],[b,y,e],[b,t,e],[a,t,e]], front, '#14252544');
    polygon([[a,t,c],[b,t,c],[b,t,e],[a,t,e]], top, '#14252544');
  };
  const outline = (x, z, shade) => {
    line([[x-.87,.025,z-.67],[x+.87,.025,z-.67],[x+.87,.025,z+.67],[x-.87,.025,z+.67],[x-.87,.025,z-.67]], shade, 3);
  };
  const grad = ctx.createLinearGradient(0, 0, 0, canvas.height);
  grad.addColorStop(0, '#dfe9e5'); grad.addColorStop(1, '#a9bfba');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let lineIndex = -5; lineIndex <= 5; lineIndex++) {
    line([[lineIndex,-.40,-3],[lineIndex,-.40,3]], '#58716d32');
    line([[-5,-.40,lineIndex / 2],[5,-.40,lineIndex / 2]], '#58716d32');
  }
  cuboid(0,-.28,0,7.38,.28,2.75,['#61726e','#52615e','#bac9c2']);
  for (const [zone, x] of Object.entries(centers)) {
    const closed = active.closed.includes(zone);
    cuboid(x,.01,0,1.85,.10,1.43, closed ? ['#9b735b','#745247','#d6af92'] : ['#657e77','#4b6860','#8bada0']);
    outline(x, 0, closed ? '#a13e25' : '#e6f2e9');
    text(closed ? `${zones[zone]} · Closed` : zones[zone], [x,-.04,1.12], 14, closed ? '#822f18' : '#233e36');
  }
  for (const x of [-3.35, 3.35]) cuboid(x,.04,-1.08,.16,2.07,.18,['#6a7e7a','#48605c','#a4b9b3']);
  cuboid(0,2.00,-1.08,6.84,.14,.23,['#819792','#4d6560','#b8cbc2']);
  const matches = active.frame?.action;
  const transition = matches && locate(active.frame.before, matches.item) && locate(active.frame.after, matches.item);
  const from = transition ? locate(active.frame.before, matches.item) : null;
  const to = transition ? locate(active.frame.after, matches.item) : null;
  const moves = from && to && from.zone !== to.zone;
  const robotX = moves ? from.x + (to.x - from.x) * active.fraction
    : matches && centers[matches.to] !== undefined ? centers[matches.to] : 0;
  cuboid(robotX,1.72,-.56,.30,.27,.97,['#425f5b','#314e4b','#819994']);
  line([[robotX,1.74,-.12],[robotX,1.60,-.12]], '#334c49', 3);
  line([[robotX-.13,1.53,-.11],[robotX-.13,1.62,-.11],[robotX+.13,1.62,-.11],[robotX+.13,1.53,-.11]], '#334c49', 3);
  if (moves || active.frame?.failure && matches) {
    const source = moves ? from.x : locate(board, matches.item)?.x;
    const destination = centers[matches.to];
    if (source !== undefined && destination !== undefined) {
      const color = active.frame.failure ? '#9c3f28' : active.frame.event ? '#a45220' : '#196d58';
      ctx.setLineDash([6, 5]);
      line([[source,.13,.81],[destination,.13,.81]], color, 3);
      ctx.setLineDash([]);
      outline(destination, 0, color);
    }
  }
  const objects = Object.values(board).flat().map(item => {
    const placement = locate(board, item);
    if (moves && item === matches.item && active.fraction < 1) {
      const t = active.fraction;
      placement.x = robotX;
      placement.y = from.y + (to.y - from.y) * t + .72 * Math.sin(Math.PI * t);
    }
    return {item, ...placement};
  }).sort((a, b) => (a.x - b.x) * Math.sin(angle) || a.y - b.y);
  for (const {item, x, y} of objects) {
    cuboid(x,y,0,1.19,.47,1.02,palette[item.split('_')[0]] || palette.gray);
    line([[x-.42,y+.08,.514],[x+.42,y+.08,.514]], '#ffffff66', 1);
    const suffix = active.uncertain?.includes(item) ? ' ?' : '';
    text(itemName(item) + suffix, [x,y+.15,.523], 12, '#ffffff');
  }
}

function locate(board, item) {
  for (const [zone, stack] of Object.entries(board)) {
    const level = stack.indexOf(item);
    if (level >= 0) return {zone, x: centers[zone], y: .12 + level * .47};
  }
  return null;
}

function description(goal) {
  if (goal.kind === 'before') return `Move ${itemName(goal.item)},  before ${itemName(goal.value)}`;
  return goal.kind === 'at' ? `${itemName(goal.item)} at ${zones[goal.value]}` : `${itemName(goal.item)} on ${itemName(goal.value)} `;
}

function passed(goal, board, history) {
  if (goal.kind === 'before') {
    const a = history.indexOf(goal.item), b = history.indexOf(goal.value);
    return a >= 0 && b > a;
  }
  if (goal.kind === 'at') return board[goal.value].includes(goal.item);
  return Object.values(board).some(stack => stack.indexOf(goal.item) > 0 && stack[stack.indexOf(goal.item) - 1] === goal.value);
}

const selected = () => records[Number(byId('scene').value)];
const span = record => Math.max(...Object.values(record.methods).map(attempts => attempts[0].frames.length));
const eventTick = record => record.methods.replan[0].frames.findIndex(frame => frame.event) + 1;
const evidenceTitles = {scan:'Scan', ask:'Ask', 'shared-move':'Shared move'};
const formatPlan = moves => moves === null ? ['Stop, No path']
  : moves.length ? moves.map((move, index) => `${index + 1}. ${itemName(move.item)} → ${zones[move.to]}`) : ['No remaining moves'];

function render(animate = false) {
  const nonce = ++generation, record = selected(), max = span(record), eventAt = eventTick(record);
  const angle = Number(byId('view').value);
  const trace = record.methods.replan[0];
  const seen = trace.frames.slice(0, tick).map(frame => frame.evidence).filter(Boolean);
  const latest = seen.at(-1);
  const belief = latest?.after || record.case.candidates || [];
  const evidence = trace.frames[tick - 1]?.evidence;
  byId('briefing').textContent = record.case.briefing || record.case.instruction;
  byId('phase').textContent = !tick ? 'Initial layout' : evidence ? evidenceTitles[evidence.type]
    : eventAt && tick === eventAt ? 'External move' : eventAt && tick > eventAt ? 'Repaired' : 'Shared actions';
  byId('perception').hidden = !record.case.active;
  if (record.case.active) {
    byId('belief').textContent = `Candidates · ${belief.map(itemName).join('、') || 'None'}`;
    const decision = latest ? `${evidenceTitles[latest.type]} candidates from  ${latest.before.length}  to  ${latest.after.length}  ` : 'No checks yet';
    const known = tick > (trace.evidence || []).length && trace.selection ? ` · Selected  ${itemName(trace.selection)}` : '';
    byId('evidence-detail').textContent = `${decision}${known} · Check cost  ${seen.reduce((sum, step) => sum + step.cost, 0)}`;
  }
  byId('tick').textContent = `Step  ${tick} / ${max}  `;
  byId('previous').disabled = tick === 0;
  byId('next').disabled = tick === max;
  byId('timeline').replaceChildren();
  for (let index = 0; index <= max; index++) {
    const reading = trace.frames[index - 1]?.evidence;
    const button = element('button', index === 0 ? 'Start' : index === eventAt ? `${index} Disruption`
      : reading ? `${index} ${evidenceTitles[reading.type]}` : String(index), index === eventAt ? 'incident' : '');
    button.type = 'button';
    if (index === tick) button.setAttribute('aria-current', 'step');
    button.addEventListener('click', () => seek(index));
    byId('timeline').append(button);
  }
  const visuals = [];
  for (const [id, ui] of Object.entries(panels)) {
    const attempt = record.methods[id][0];
    const frame = attempt.frames[Math.min(tick, attempt.frames.length) - 1];
    const board = frame?.after || record.case.initial;
    const end = tick >= attempt.frames.length;
    const failure = frame?.failure || (end ? attempt.failure : null);
    const event = attempt.frames.find(entry => entry.event)?.event;
    ui.title.textContent = record.case.comparison?.[id] || policies[id];
    ui.status.textContent = end ? attempt.success ? 'Goal reached' : id === 'replan' && failure?.code === 'no_route' ? 'Stopped' : 'Blocked'
      : frame?.event ? 'Disruption' : tick ? 'Running' : 'Pending';
    ui.status.classList.toggle('bad', Boolean(failure));
    ui.message.textContent = failure && statusText[failure.code] ? statusText[failure.code](failure)
      : frame?.evidence ? `${evidenceTitles[frame.evidence.type]}. Candidates ${frame.evidence.after.map(itemName).join('、')}. `
      : frame?.event?.kind === 'closure' ? `${zones[frame.event.zone]}Closed. `
      : frame?.event && frame.action ? `Operator moved ${itemName(frame.action.item)} to ${zones[frame.action.to]}. `
      : frame?.action ? `Robot moved ${itemName(frame.action.item)} to ${zones[frame.action.to]}. ` : 'Three zones ready. ';
    const displayedGoals = record.case.active && tick < max ? record.case.commitments : record.case.goals;
    ui.goals.replaceChildren(...displayedGoals.map(goal => {
      const hit = passed(goal, board, frame?.history || []);
      return element('li', `${hit ? '✓' : '○'} ${description(goal)}`, hit ? 'passed' : '');
    }));
    ui.actions.hidden = tick < eventAt || !event;
    const edits = attempt.repair?.edit_distance;
    ui.compared.replaceChildren(...(event ? formatPlan(event.new).map(move => element('li', move)) : []));
    if (edits !== undefined && edits !== null) ui.compared.append(element('li', `Edit cost ${edits}`));
    ui.canvas.setAttribute('aria-label', Object.entries(board).map(([zone, stack]) =>
      `${zones[zone]}${stack.length ? 'Bottom to top ' + stack.map(itemName).join('、') : ' empty'}`).join('；'));
    visuals.push({ui, board, frame, moving: tick <= attempt.frames.length && !frame?.failure});
  }
  const started = performance.now();
  function paint(now) {
    if (nonce !== generation) return;
    const t = animate && !reduced.matches ? Math.min(1, (now - started) / 440) : 1;
    for (const {ui, board, frame, moving} of visuals) {
      draw(ui.canvas, board, angle, {frame, closed: frame?.closed || [], fraction: moving ? t : 1,
        uncertain: belief.length > 1 && tick <= (trace.evidence || []).length ? belief : []});
    }
    if (t < 1) requestAnimationFrame(paint);
  }
  paint(started);
}

function pause() {
  clearInterval(timer); timer = null; byId('play').textContent = 'Play';
}
function seek(value) {
  pause();
  const previous = tick;
  tick = Math.max(0, Math.min(value, span(selected())));
  render(tick === previous + 1);
}

byId('scene').replaceChildren(...records.map((record, index) => new Option(record.case.title || record.case.id, index)));
byId('scene').addEventListener('change', () => seek(0));
byId('view').addEventListener('change', () => render());
byId('previous').addEventListener('click', () => seek(tick - 1));
byId('next').addEventListener('click', () => seek(tick + 1));
byId('reset').addEventListener('click', () => seek(0));
byId('play').addEventListener('click', () => {
  if (timer !== null) {pause(); return;}
  if (tick >= span(selected())) {tick = 0; render();}
  byId('play').textContent = 'Pause';
  timer = setInterval(() => {
    tick += 1; render(true);
    if (tick >= span(selected())) pause();
  }, 870);
});
const params = new URLSearchParams(location.search);
const caseIndex = records.findIndex(record => record.case.id === params.get('scene'));
if (caseIndex >= 0) byId('scene').value = String(caseIndex);
else if (records[0].case.active) {
  const contrast = records.findIndex(record => {
    const left = record.methods['open-loop'][0].repair.edit_distance;
    const right = record.methods.replan[0].repair.edit_distance;
    return Number.isInteger(left) && Number.isInteger(right) && right < left;
  });
  if (contrast >= 0) byId('scene').value = String(contrast);
}
tick = params.has('step') && /^\d+$/.test(params.get('step'))
  ? Math.min(Number(params.get('step')), span(selected())) : Math.min(eventTick(selected()) + 1, span(selected()));
render();
