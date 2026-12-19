'use strict';

// Read the current preview only. Never assume that a missing dialog means a table is open.
const gamePackages = ['com.rstgames.durak.huawei','com.rstgames.durak','com.rstgames.durak.rustore'];
function gamePhase(rgba, width, height) {
  if (width !== 216 || height !== 444 || rgba.length !== width*height*4) return 'unknown';
  const fraction = (x1,y1,x2,y2,match) => {
    let n=0;
    for(let y=y1;y<y2;y++) for(let x=x1;x<x2;x++){
      const offset=(y*width+x)*4;
      if(match(rgba[offset],rgba[offset+1],rgba[offset+2])) n++;
    }
    return n/((x2-x1)*(y2-y1));
  };
  const red=(r,g,b)=>r>60 && r>g*1.6 && r>b*1.3;
  const dark=(r,g,b)=>r<60 && g<60 && b<60;
  const white=(r,g,b)=>Math.min(r,g,b)>236;
  const teal=(r,g,b)=>r<110 && g-r>45 && b-r>39;
  const blue=(r,g,b)=>b>145 && b-r>89 && b-g>45;
  const crown=fraction(94,59,122,75,red);
  const spade=fraction(99,101,117,129,dark);
  if(crown<0.7 || spade<0.82) return 'unknown';
  if(fraction(17,188,198,256,white)>.75 &&
     fraction(64,232,99,245,teal)>.06 && fraction(110,232,188,245,teal)>.06) return 'auth';
  if(fraction(25,227,41,244,red)>.45 && fraction(20,365,196,424,white)>.73 &&
     fraction(78,406,139,420,blue)>.04) return 'hms';
  if(fraction(95,370,121,386,red)>.75 && fraction(5,35,27,394,white)>.86 &&
     fraction(85,404,120,419,dark)>.08) return 'loading';
  return 'unknown';
}

function readGamePhase(image) {
  if (Math.abs(image.naturalWidth/image.naturalHeight - 1080/2220) > 0.012) return 'unknown';
  const canvas = document.createElement('canvas');
  canvas.width=216; canvas.height=444;
  const context = canvas.getContext('2d',{willReadFrequently:true});
  if (!context) return 'unknown';
  context.drawImage(image,0,0,216,444);
  return gamePhase(context.getImageData(0,0,216,444).data,216,444);
}

function gameReport(view) {
  if (view?.phase === 'table' && typeof view.report === 'string') return view.report;
  if (view?.phase === 'setup') return 'Открыты настройки «Создать игру». Раздача ещё не началась.';
  if (view?.phase === 'registration') {
    return 'Регистрация. Выберите ник и ознакомьтесь с условиями на телефоне.';
  }
  if (view?.phase !== 'profile') return '';
  if (![view.credits, view.coins].every(n => Number.isSafeInteger(n) && n >= 0)) {
    return 'Профиль открыт. Не удалось прочитать баланс целиком.';
  }
  const fmt = n => n.toLocaleString('ru-RU');
  return 'Профиль · Кредиты ' + fmt(view.credits) + ' · Монеты ' + fmt(view.coins);
}

// Each modal gets its own frame receipt, gesture state and refresh timer.
function openPhone(device) {
  if (!device?.ref) return;
  activeId = '';
  dialog('VSPhone · ' + device.code, `
    <div class="vs-layout">
      <div class="vs-stage">
        <div class="vs-display">
          <img alt="Экран облачного телефона" draggable="false" hidden>
          <span class="vs-marker" hidden></span>
        </div>
        <div class="vs-wait">Получаю изображение…</div>
      </div>
      <div class="vs-side">
        <div><h3>${esc(device.name)}</h3><small>Аренда до ${esc(device.expires)}</small></div>
        <div class="vs-info" role="status" aria-live="polite"></div>
        <div class="vs-game" hidden>
          <strong>Дурак Онлайн</strong>
          <small id="vs-phase" role="status"></small>
          <button type="button" class="outline" id="vs-game-start" hidden disabled>Открыть игру</button>
        </div>
        <div class="vs-row">
          <button type="button" class="outline" id="vs-refresh">↻ Обновить</button>
          <label class="check"><input type="checkbox" id="vs-auto"> Каждые 5 с</label>
        </div>
        <div class="vs-separator"></div>
        <label class="check vs-enable"><input type="checkbox" id="vs-enable"> Управлять телефоном</label>
        <p id="vs-hint">Открыт просмотр. Для нажатий и свайпов включите управление.</p>
        <div class="vs-nav">
          <button type="button" data-keycode="back" class="outline" disabled>‹ Назад</button>
          <button type="button" data-keycode="home" class="outline" disabled>⌂ Домой</button>
          <button type="button" data-keycode="recent" class="outline" disabled>▢ Обзор</button>
        </div>
        <div class="vs-separator"></div>
        <button type="button" class="outline" id="vs-apps">Показать приложения</button>
        <div id="vs-list" hidden>
          <select aria-label="Установленные приложения" id="vs-package"></select>
          <div class="vs-row"><button type="button" class="primary" id="vs-start" disabled>Открыть</button>
          <button type="button" class="danger" id="vs-stop" disabled>Остановить</button></div>
        </div>
        <small id="vs-app-info"></small>
        <button type="button" class="outline" id="vs-task" hidden>Проверить команду</button>
        <small class="vs-result" aria-live="polite"></small>
      </div>
    </div>`);
  modal.classList.add('vs-modal');
  const root = box.querySelector('.vs-layout');
  const find = sel => root.querySelector(sel);
  const screen = find('img'), info = find('.vs-info'), marker = find('.vs-marker');
  const refresh = find('#vs-refresh'), auto = find('#vs-auto'), enable = find('#vs-enable');
  const apps = find('#vs-apps'), select = find('#vs-package'), task = find('#vs-task');
  const start = find('#vs-start'), stop = find('#vs-stop'), result = find('.vs-result');
  const game = find('.vs-game'), phase = find('#vs-phase'), launch = find('#vs-game-start');
  let gamePackage = '', detected = 'unknown', report = '';
  function showGame() {
    game.hidden = !gamePackage && detected === 'unknown';
    launch.hidden = !gamePackage || detected !== 'unknown';
    phase.textContent = report || ({
      auth:'Игра сообщила об отмене авторизации. Проверьте вход на телефоне.',
      hms:'Игра запрашивает HMS Core. Решение об установке принимается на телефоне.',
      loading:'Загрузка игры. Обновите кадр через несколько секунд.',
      unknown:'Игра установлена. Текущий экран не распознан.'
    })[detected];
  }
  function clearReport() {
    frame = '';
    report = '';
    detected = 'unknown';
    game.hidden = true;
    phase.textContent = '';
  }
  const nav = [...root.querySelectorAll('[data-keycode]')];
  const alive = () => modal.open && root.isConnected;
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const call = (action, data={}) => api('phone/' + action, {ref: device.ref, ...data});
  let busy = false, frame = '', pending = false, point = null, captured = 0, cooldown = 0;
  function update() {
    const stale = frame && Date.now() - captured > 42000;
    if (report && (stale || (detected === 'table' && Date.now()-captured > 8500))) {
      phase.textContent = 'Кадр устарел. Обновите экран.';
    }
    const delay = Math.max(0, Math.ceil((cooldown - Date.now())/1000));
    const ready = !!frame && !busy && !pending && !stale && !delay && enable.checked;
    screen.classList.toggle('vs-active', ready);
    for (const b of nav) b.disabled = !ready;
    start.disabled = stop.disabled = !ready || !select.value;
    launch.disabled = !ready || !gamePackage || detected !== 'unknown';
    refresh.disabled = apps.disabled = task.disabled = busy;
    task.hidden = !pending;
    find('#vs-hint').textContent = pending ? 'Дождитесь результата предыдущей команды.' :
      !enable.checked ? 'Открыт просмотр. Для нажатий и свайпов включите управление.' :
      stale ? 'Кадр устарел. Обновите экран перед нажатием.' :
      delay ? 'Следующая команда через ' + delay + ' с.' :
      'Действия выполняются на реальном телефоне. Нажмите на экран или проведите по нему.';
    return ready;
  }
  async function run(fn) {
    if (busy || !alive() || point) return;
    busy = true;
    update();
    findError('');
    try { await fn() }
    catch (e) {
      if (alive()) {
        findError(e.message);
        if (!frame) info.textContent = 'Обновите экран перед следующей командой.';
        if (screen.hidden) find('.vs-wait').textContent = 'Экран недоступен';
        auto.checked = false;
      }
    } finally { busy = false; if (alive()) update() }
  }
  function findError(text) {
    if (alive()) box.querySelector('#modalError').textContent = text;
  }
  async function capture() {
    clearReport();
    info.textContent = 'Обновляю экран…';
    const view = await call('frame');
    if (!alive()) return;
    pending = view.pending;
    screen.src = view.image;
    await screen.decode();
    if (!alive()) return;
    if (screen.naturalWidth !== view.width || screen.naturalHeight !== view.height) {
      throw Error('Размер изображения изменился. Обновите экран.');
    }
    screen.hidden = false;
    find('.vs-wait').hidden = true;
    captured = Date.now();
    frame = view.frame;
    report = gameReport(view.game);
    if (report) detected = view.game.phase;
    else {
      try { detected = readGamePhase(screen) } catch { detected = 'unknown' }
    }
    showGame();
    info.textContent = view.width + ' × ' + view.height + '  ·  Кадр в ' + new Date().toLocaleTimeString('ru-RU');
  }
  async function checkTask() {
    for (let attempt=0; attempt<4 && alive() && pending; attempt++) {
      await wait(1100);
      if (!alive()) return;
      const state = await call('task');
      pending = state.pending;
      result.textContent = state.message;
    }
    if (!alive()) return;
    if (pending) result.textContent = 'Пока нет подтверждения. Нажмите «Проверить команду».';
    await wait(450);
    if (alive()) await capture();
  }
  function command(action, fields={}) {
    if (!update()) return;
    const receipt = frame;
    run(async () => {
      clearReport();
      cooldown = Date.now()+2200;
      result.textContent = 'Отправляю команду…';
      try {
        const answer = await call('action', {action, frame: receipt, confirm:true, ...fields});
        pending = answer.pending;
        result.textContent = answer.message;
      } catch (e) {
        result.textContent = 'Проверьте экран. Команда не повторится автоматически.';
        throw e;
      }
      await checkTask();
    });
  }
  function coords(event) {
    const r = screen.getBoundingClientRect();
    const x = Math.floor((event.clientX - r.left) * screen.naturalWidth / r.width);
    const y = Math.floor((event.clientY - r.top) * screen.naturalHeight / r.height);
    if (!(x>=0 && y>=0 && x<screen.naturalWidth && y<screen.naturalHeight)) return null;
    return {x,y};
  }
  function cancel() {
    point = null;
    marker.hidden = true;
  }
  screen.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0 || !update()) return;
    const pos = coords(e);
    if (!pos) return;
    e.preventDefault();
    point = {...pos, pointer:e.pointerId};
    screen.setPointerCapture(e.pointerId);
    marker.style.left = (pos.x / screen.naturalWidth * 100)+'%';
    marker.style.top = (pos.y / screen.naturalHeight * 100)+'%';
    marker.hidden = false;
  };
  screen.onpointercancel = screen.onlostpointercapture = cancel;
  screen.onpointerup = e => {
    if (point?.pointer !== e.pointerId) return;
    const {x,y} = point, end = coords(e);
    cancel();
    if (!end) return;
    if (Math.hypot(end.x-x, end.y-y) < 14) command('tap',{x,y});
    else command('swipe',{x,y,endX:end.x,endY:end.y});
  };
  enable.onchange = () => { cancel(); update() };
  for (const b of nav) b.onclick = () => command(b.dataset.keycode);
  refresh.onclick = () => run(capture);
  task.onclick = () => run(checkTask);
  start.onclick = () => command('start',{package:select.value});
  launch.onclick = () => command('start',{package:gamePackage});
  stop.onclick = () => {
    if (confirm('Остановить ' + select.selectedOptions[0].textContent + ' на телефоне ' + device.code + '? Несохранённые данные могут потеряться.')) {
      command('stop',{package:select.value,confirmStop:true});
    }
  };
  apps.onclick = () => run(async () => {
    find('#vs-app-info').textContent = 'Запрашиваю список…';
    find('#vs-list').hidden = true;
    select.replaceChildren();
    const items = await call('apps');
    if (!alive()) return;
    gamePackage = gamePackages.find(pkg => items.some(item => item.package === pkg)) || '';
    showGame();
    for (const app of items) select.add(new Option(app.name + ' · ' + app.package, app.package));
    find('#vs-list').hidden = !items.length;
    find('#vs-app-info').textContent = items.length ? '' : 'VSPhone вернул пустой список. Можно открыть приложение касанием на экране.';
    apps.textContent = 'Обновить приложения';
  });
  function visibility() {
    if (document.hidden) {
      cancel();
      enable.checked = false;
      update();
    }
  }
  document.addEventListener('visibilitychange',visibility);
  const timer = setInterval(() => {
    if (!alive() || document.hidden || busy || point) return;
    update();
    if (auto.checked && Date.now()-captured >= 5000) run(capture);
  }, 500);
  modal.addEventListener('close', () => {
    clearInterval(timer);
    document.removeEventListener('visibilitychange',visibility);
    screen.removeAttribute('src');
    modal.classList.remove('vs-modal');
    if (root.isConnected) box.replaceChildren();
  }, {once:true});
  run(capture);
}
