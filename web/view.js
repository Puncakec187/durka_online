'use strict';
const $=sel=>document.querySelector(sel);
const layout=$('#content'), modal=$('#modal'), box=$('#body');
const esc=v=>String(v??'').replace(/[<>"'&]/g,x=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[x]));
const uid=()=>crypto.randomUUID().replaceAll('-','').slice(0,10).toUpperCase();
const num=v=>Number(v).toLocaleString('ru-RU'), rub=c=>num(c/100)+' ₽', signed=x=>(x>0?'+':'')+num(x);
const compact=v=>v>=1000000?num(Math.round(v/1000)/1000)+' млн':v>=10000?num(Math.round(v/100)/10)+' тыс.':num(v);
const stamp=t=>new Date(t*1000).toLocaleTimeString('ru-RU');
const shapes={
home:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
orders:'M5 3h14v19l-3.5-2-3.5 2-3.5-2L5 22z M9 8h6 M9 13h4',
lots:'M3 3h9l9 9-9 9-9-9z M8 7a1 1 0 1 0 .01 0',
cloud:'M6 18a5 5 0 0 1 0-10 7 7 0 0 1 13 2 4 4 0 1 1 0 8z',
log:'M3 11a9 9 0 1 1 2 7 M3 4v7h6 M12 7v5l4 2',
pause:'M8 5v14 M16 5v14',play:'M6 4v16l13-8z',plus:'M12 5v14M5 12h14',arrow:'M4 12h15m-6-6 6 6-6 6',
close:'M5 5l14 14M19 5 5 19',coins:'M3 7a9 4 0 1 0 18 0 9 4 0 1 0-18 0M3 7v10a9 4 0 0 0 18 0V7M3 12a9 4 0 0 0 18 0',
game:'M5 3h11a2 2 0 0 1 2 2v13H5z M9 21h12V7 M11 7l3 3-3 3-3-3z',
send:'M3 11 21 3l-7 18-3-8z M11 13 21 3',download:'M12 3v12m-5-5 5 5 5-5 M4 16v5h16v-5',
settings:'M4 7h3m5 0h8M4 17h8m5 0h3M7 7a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0 M12 17a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0',
check:'M4 12l5 5L20 6'
};
const icon=(i,n=19)=>`<svg width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${shapes[i]}"/></svg>`;
const routes={
home:['Обзор','Тестовые партии и заказы на этом компьютере. Реальные кредиты не расходуются.'],
orders:['Заказы','Создайте тестовую оплату, проверьте диалог с покупателем и выдачу по частям.'],
lots:['Лоты и лимиты','Изменения применяются к симуляции. Публикация на FunPay отключена.'],
cloud:['Подключения','Ручное управление арендованным телефоном и проверка сервисов.'],
log:['Журнал','Последние события симуляции. Время указано по часам этого компьютера.']};
let state, route='', filter='all', activeId='', rendered='', toastTimer, locked=false, polling=false;
const cache={};
const headers={'X-Trefa':$('meta[name=trefa]').content,'Content-Type':'application/json'};
async function api(url,body){
 const res=await fetch('/api/'+url,{headers,...(body===undefined?{}:{method:'POST',body:JSON.stringify(body)})});
 const result=await res.json();
 if(!res.ok) throw Error(result.error||'Запрос не выполнен');
 return result;
}
function toast(text){
 const node=$('#toast'); clearTimeout(toastTimer);node.textContent=text;node.hidden=false;
 toastTimer=setTimeout(()=>node.hidden=true,3200);
}
function error(e){if(modal.open&&$('#modalError'))$('#modalError').textContent=e.message;else toast(e.message)}
const tag=(text,color='')=>`<span class="tag ${color}">${esc(text)}</span>`;
const sw=(key,v,title,id='')=>`<button class="switch" type="button" aria-label="${esc(title)}" role="switch" aria-checked="${!!v}" data-act="switch" data-key="${key}" data-id="${id}"></button>`;
const sum=k=>state.devices.reduce((s,d)=>s+d[k],0);
const head=(title,extra='')=>`<div class="bar between"><h2>${title}</h2>${extra}</div>`;
const blank=(title,msg,act='')=>`<div class="empty"><div class="symbol">${icon('orders',23)}</div><h3>${title}</h3><p>${msg}</p>${act}</div>`;
const metric=(i,label,value)=>`<div class="card metric"><div class="symbol">${icon(i,23)}</div><div><p>${label}</p><strong>${value}</strong></div></div>`;
function chart(){
 const seq=state.history.map(h=>h.balance);let lo=Math.min(...seq),hi=Math.max(...seq);
 const points=seq.map((n,i)=>[i*620/Math.max(1,seq.length-1),hi===lo?48:79-64*(n-lo)/(hi-lo)]);
 if(points.length===1)points.push([620,48]);
 const line=points.map(([x,y])=>x+','+y).join(' ');
 return `<svg class="chart" viewBox="0 0 620 110" preserveAspectRatio="none" role="img" aria-label="Изменение общего баланса">
 <defs><linearGradient id="fade" x2="0" y2="1"><stop stop-color="#bffb86" stop-opacity=".25"/><stop offset="1" stop-color="#bffb86" stop-opacity="0"/></linearGradient></defs>
 <path stroke="#e1ffdf" opacity=".14" stroke-dasharray="4 5" d="M0 16h620M0 48h620M0 80h620"/>
 <polygon points="0,110 ${line} 620,110" fill="url(#fade)"/>
 <polyline points="${line}" fill="none" stroke="#baf888" stroke-width="2.8" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>
 <div class="chartnote">${seq.length>1?'Баланс за последние '+(seq.length-1)+' шагов':'График обновится после запуска'}</div>`;
}
function device(d){
 const c=state.settings,order=state.orders.find(o=>o.device===d.id&&['sending','review'].includes(o.status));
 const label=!d.enabled?'Отключён':order?.status==='review'?'Сверка':!c.running?'Пауза':order?(c.delivery?'Выдача':'Ожидание'):!c.farming?'Свободен':d.balance-c.stake<c.reserve?'Резерв':'Фарм';
 return `<div class="device"><div class="profile"><div class="avatar ${d.id%2?'':'violet'}">${d.id%2?'♣':'♠'}</div><div><b>${esc(d.name)}</b><small>${num(d.wins)} из ${num(d.games)} побед</small></div></div>
 <div class="right"><b>${num(d.balance)}</b><small>${label}</small></div>${sw('device',d.enabled,d.name,d.id)}</div>`;
}
function progress(o){
 return `<div>${num(o.delivered)} / ${num(o.amount)}<div class="progress"><div style="width:${o.delivered*100/o.amount}%"></div></div></div>`;
}
function status(o){
 return tag(state.labels[o.status],({done:'green',review:'red',queued:'gold',sending:'green'})[o.status]);
}
function orderTable(list,mini=false){
 if(!list.length)return blank('Здесь пока пусто',filter!=='all'&&!mini?'Выберите другой фильтр.':'Проверьте путь от оплаты до выдачи.',`<button data-act="create" class="link">Создать заказ ${icon('arrow',16)}</button>`);
 if(mini)return `<div class="devices">${list.map(o=>`<div class="device"><button data-act="open" class="link" data-id="${o.id}">${o.id}</button><b>${compact(o.amount)} кр.</b>${status(o)}</div>`).join('')}</div>`;
 return `<div class="scroll"><table><thead><tr><th>Заказ</th><th>Покупатель</th><th>Выдано, кр.</th><th>Сумма</th><th>Статус</th><th></th></tr></thead><tbody>${list.map(o=>`<tr data-act="open" data-id="${o.id}">
 <td><button class="link">${o.id}</button><small>${stamp(o.created)}</small></td><td>${esc(o.buyer)}<small>${esc(o.nick)||'Ник не указан'}</small></td>
 <td>${progress(o)}</td><td>${rub(o.price)}</td><td>${status(o)}</td><td>${icon('arrow')}</td></tr>`).join('')}</tbody></table></div>`;
}
function journal(limit=60){
 return `<div class="card">${head('События',limit<60?'<a class="link" href="#log">Весь журнал →</a>':'') }${state.journal.slice(0,limit).map(r=>`<div class="feed"><time>${stamp(r.ts)}</time><i class="dot ${r.kind}"></i><span>${esc(r.body)}</span></div>`).join('')}</div>`
}
function home(){
 let c=state.settings,s=state.stats,delta=sum('delta');
 return `<div class="grid">
 <div class="grid overview">
 <div class="hero card"><div class="pad"><div class="between"><span class="muted">Общий баланс игроков</span>${tag(c.running?'● В работе':'На паузе',c.running?'green':'')}</div>
 <div class="amount">${num(sum('balance'))} <span>кр.</span></div>
 <span class="gain ${delta<0?'negative':''}">${signed(delta)} кр.</span><span class="muted">за все партии</span></div>${chart()}</div>
 <div class="card pad control"><h2>Автоматизация</h2>
 <div class="row"><div><b>Автофарм</b><br><small>Ставка ${num(c.stake)} кр.</small></div>${sw('farming',c.farming,'Автофарм')}</div>
 <div class="row"><div><b>Автовыдача</b><br><small>До ${num(c.limit)} кр. за шаг</small></div>${sw('delivery',c.delivery,'Автовыдача')}</div>
 <a class="outline inline" style="justify-content:center;font-size:14px;font-weight:600" href="#lots">${icon('settings',17)} Настроить лимиты</a></div>
 </div>
 <div class="grid metrics">${metric('game','Партий сыграно',num(sum('games')))}${metric('send','Выдано кредитов',compact(s.sent))}${metric('coins','Тестовая выручка',rub(s.revenue))}</div>
 <div class="grid half">
 <div class="card">${head('Игроки',tag('Виртуальные'))}<div class="devices">${state.devices.map(device).join('')}</div>
 <div class="between" style="padding:6px 23px 18px"><small>Резерв · ${num(c.reserve)} кр.</small><button class="link" data-act="topup">+ Тестовые кредиты</button></div></div>
 <div class="card">${head('Заказы',`<a class="link" href="#orders">Все заказы →</a>`)}${orderTable(state.orders.slice(0,3),true)}</div></div>
 ${journal(4)}</div>`;
}
function orders(){
 const s=state.stats;
 let list=state.orders.filter(o=>filter==='all'||(filter==='open'?!['done','cancelled'].includes(o.status):o.status===filter));
 return `<div class="grid"><div class="grid metrics">${metric('orders','Всего заказов',s.total)}${metric('log','В работе',s.pending)}${metric('check','Выдано',s.closed)}</div>
 <div class="card"><div class="bar between"><div class="filters">${Object.entries({all:'Все',open:'Активные',done:'Выданные',cancelled:'Отменённые'}).map(([v,n])=>`<button class="${filter===v?'active':''}" data-act="filter" data-key="${v}">${n}</button>`).join('')}</div>
 <button class="subtle" data-act="csv">${icon('download',16)} Экспорт CSV</button></div>${orderTable(list)}</div>
 <small>Показаны до 200 записей, сначала активные. Экспорт включает всю историю симуляции.</small></div>`;
}
const field=(key,label,value,min,max,step=1)=>`<label>${label}<input required type="number" step="${step}" name="${key}" min="${min}" max="${max}" value="${value}"></label>`;
function lots(){
 const c=state.settings;
 return `<form id="limits" class="setup"><div class="card pad stack"><h2>Параметры симуляции</h2>
 ${field('rate','Цена за миллион, ₽',c.rate/100,1,100000,.01)}
 ${field('stake','Ставка в партии, кр.',c.stake,1,500000)}
 ${field('limit','Лимит за один шаг выдачи, кр.',c.limit,1,500000)}
 ${field('reserve','Неприкосновенный остаток, кр.',c.reserve,0,100000000)}
 ${field('fee','Игровая комиссия в модели, %',c.fee,0,40)}
 <div class="note">Комиссия оплачивается из баланса игрока. Цена, комиссия и максимальная ставка заказа фиксируются при его создании. Эти числа заданы для теста.</div>
 <button class="primary" type="submit">${icon('check')} Сохранить настройки</button></div>
 <div class="card">${head('Доступные лоты')}<div class="scroll"><table><thead><tr><th>Номинал</th><th>Цена</th><th>С комиссией, кр.</th></tr></thead><tbody>
 ${state.lots.map(l=>`<tr data-size="${l.amount}"><td><label class="check"><input name="lot" type="checkbox" value="${l.amount}" ${l.enabled?'checked':''}>${num(l.amount)}</label></td><td>${rub(l.price)}</td><td>${num(Math.ceil(l.amount*100/(100-c.fee)))}</td></tr>`).join('')}</tbody></table></div></div></form>`
}

function remote(kind){
 const data=cache[kind];if(!data)return '';
 if(!data.length)return '<p>Нет доступных записей.</p>';
 if(kind==='phones'){
  const names={'99':'Загрузка','100':'В норме','101':'Снимок','102':'Перезапуск','103':'Сброс','104':'Ошибка','105':'Ошибка сброса','106':'Обслуживание','119':'Подготовка'};
  return data.map((r,i)=>{
   const ready=r.status==='100';
   const expires=/^\d{13}$/.test(r.expires)?new Date(+r.expires).toLocaleString('ru-RU',{timeZone:'Europe/Moscow'})+' МСК':r.expires;
   return `<div class="vs-device"><div class="vs-id"><span aria-hidden="true"><svg width="23" height="27" viewBox="0 0 24 28" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="4" y="1" width="16" height="26" rx="4"/><path d="M10 23h4"/></svg></span>
     <div><b>${esc(r.name)} · ${esc(r.code)}</b><small>Аренда до ${esc(expires)}</small></div></div>
     ${tag(names[r.status]||'Статус '+r.status,ready?'green':'')}
     ${r.ref?`<button class="primary" data-act="phone" data-id="${i}" ${ready?'':'disabled'}>Открыть экран ${icon('arrow',16)}</button>`:'<small>Перезапустите Connect.cmd для управления</small>'}</div>`
  }).join('')
 }
 let headings={sales:['Заказ','Описание','Сумма','Статус'],catalog:['Модель','Android','Срок','В пакете','Цена пакета','Доступные регионы']}[kind];
 return `<div class="scroll"><table><thead><tr>${headings.map(t=>'<th>'+t+'</th>').join('')}</tr></thead>
 <tbody>${data.map(r=>{
 const vals=kind==='sales'?[r.id,r.title,r.price,r.state]:[r.name,r.android,r.minutes%1440===0?r.minutes/1440+' дн.':r.minutes+' мин.',r.units,'$'+(r.price/100).toFixed(2),r.regions.join(', ')||'Нет данных'];
 return '<tr>'+vals.map((v,i)=>`<td class="${(kind==='sales'&&i===1)||i===5?'tabletext':''}">${esc(v)}</td>`).join('')+'</tr>';
 }).join('')}</tbody></table></div>`
}
function cloud(){
 const s=state.services;
 const badge=ok=>ok?tag('Ключи заданы','green'):tag('Нет ключей');
 const btn=(key,label,yes)=>`<button class="outline" data-act="sync" data-key="${key}" ${yes?'':'disabled'}>${label}</button>`;
 return `<div class="grid"><section class="card pad stack"><div class="between"><h2>VSPhone</h2>${badge(s.vs)}</div>
 <p>Выберите устройство, чтобы увидеть его экран. Касания включаются отдельно. Аренда и продление недоступны.</p>
 <div class="filters">${btn('phones',cache.phones?'Обновить устройства':'Список устройств',s.vs)}${btn('catalog','Загрузить тарифы',s.vs)}</div>
 ${remote('phones')}${remote('catalog')}</section>
 <div class="card pad stack"><div class="between"><h2>FunPay</h2>${badge(s.funpay)}</div>
 <p>Здесь видна первая страница всех продаж. В рабочую очередь попадают только заказы кредитов «Дурака Онлайн».</p>
 <div>${btn('sales','Проверить продажи',s.funpay)}</div>${remote('sales')}</div>
 <div class="card pad stack"><div class="between"><h2>Telegram</h2>${s.telegram?tag(state.health.tg||'Подключение'):tag('Нет ключей')}</div>
 <p>В личном чате откройте <b>/menu</b> для управления телефонами, черновиками лотов и заказами.</p>
 <div class="filters">${['/menu','/check','/orders','/phones','/farm','/lots','/game','/settings','/pause','/help'].map(c=>`<code class="pill">${c}</code>`).join('')}</div></div>
 <section class="card pad stack"><h2>Подключение на этом ПК</h2><p>Откройте <b>Connect.cmd</b>. При первом запуске введите ключи и ID. Диспетчер учётных данных Windows запомнит их для вашего профиля. Enter пропускает сервис.</p>
 <p>Чтобы добавить, заменить или удалить ключи, откройте <b>Keys.cmd</b>. После изменений перезапустите <b>Connect.cmd</b>.</p>
 <div class="note">API-ключи и пароли не нужно отправлять в чат. Для теста без подключений откройте <b>Start.cmd</b>.</div>
 <div><button class="danger" data-act="shutdown">Остановить сервер Трефы</button></div></section></div>`
}
function seller(d){
 if(!d.today) return '<div class="card pad">Получаю данные VSPhone и FunPay…</div>';
 const fresh=d.sales && !d.fp_error && !d.partial;
 const devices=d.phones.map(p=>`<tr><td>Телефон ${p.display_number} · ${esc(p.suffix)}</td><td>${p.online?'В сети':'Нет связи'}</td><td>${p.balance==null?'—':num(p.balance)}</td><td>${p.seen?stamp(p.seen):'—'}</td><td>${esc(p.status||p.phase||'—')}</td></tr>`).join('');
 return `<div class="stack"><div class="card pad stack"><div class="between"><h2>Продажи кредитов</h2>${tag(fresh?'FunPay · '+stamp(d.sales):'Нет полной сводки')}</div>
 <div class="scroll"><table><thead><tr><th>Период</th><th>Закрыто</th><th>Выручка</th><th>Кредиты</th></tr></thead><tbody>
 ${[['Сегодня',d.today],['7 дней',d.week]].map(([label,r])=>`<tr><td>${label}</td><td>${fresh?num(r.n):'—'}</td><td>${fresh?rub(r.money):'—'}</td><td>${fresh?num(r.credits):'—'}</td></tr>`).join('')}</tbody></table></div>
 <p>Оплачено · ${d.pending} &nbsp; Сверка · ${d.review} &nbsp; Предложения FunPay · ${d.offers??'—'}</p></div>
 <div class="card pad stack"><div class="between"><h2>Телефоны</h2>${tag(d.vs_error||'VSPhone')}</div>
 <div class="scroll"><table><thead><tr><th>Устройство</th><th>Статус</th><th>Последний баланс</th><th>Время</th><th>Состояние</th></tr></thead><tbody>${devices}</tbody></table></div>
 <p>Фарм · ${d.farm?'включён':'на паузе'} &nbsp; Диалоги · ${d.chat?'включены':'на паузе'} &nbsp; Выдача · ${d.delivery?'включена':'на паузе'}</p>
 <div class="note">Управление в Telegram через /menu. Для остановки отправьте /pause. Лоты на площадку не публикуются.</div></div></div>`;
}
function render(force=false){
 const live=state.health.live;
 const tabs=live?{home:['Durak Credits','Продажи FunPay и телефоны VSPhone'],cloud:routes.cloud}:routes;
 const next=Object.hasOwn(tabs,location.hash.slice(1))?location.hash.slice(1):'home';
 const moved=route!==next;
 route=next;
 if(moved){
   $('#nav').innerHTML=Object.entries(tabs).map(([k,[v]])=>`<a href="#${k}" class="${k===route?'active':''}">${icon(k)}${v}</a>`).join('');
   $('#page').textContent=tabs[next][0];$('#subtitle').textContent=tabs[next][1];
   $('#mode').textContent=next==='cloud'?'Сервисы':'Симуляция';$('#mode').className=next==='cloud'?'read':'';
   $('.tools').style.visibility=next==='cloud'?'hidden':'visible';window.scrollTo(0,0);
   if(live){$('.tools').style.visibility='hidden'; $('#mode').textContent='Рабочая панель';}
   $('#nav .active')?.scrollIntoView({block:'nearest',inline:'nearest'});
 }
 const running=state.settings.running;
 const run=$('#run');run.innerHTML=icon(running?'pause':'play',16)+(running?'Пауза':'Запустить');
 run.disabled=!!state.health.error;
 $('#new').innerHTML=icon('plus',17)+'Тестовый заказ';$('#new').disabled=false;
 $('#alert').hidden=!state.health.error;$('#alert').textContent=state.health.error||'';
 if(!moved&&!force&&route==='lots')return;
 const view=live && route==='home'?seller(live):({home,orders,lots,cloud,log:()=>journal()})[route]();
 if(view!==rendered||moved||force){
   const scroll=$('.scroll')?.scrollLeft;layout.innerHTML=view;rendered=view;
   if(scroll&&!moved&&$('.scroll'))$('.scroll').scrollLeft=scroll;
 }
}
function dialog(title,html){
 box.innerHTML=`<div class="stack"><div class="between"><h2>${esc(title)}</h2><button class="close" data-act="close" aria-label="Закрыть">${icon('close')}</button></div>${html}</div><div id="modalError" role="alert"></div>`;
 if(!modal.open)modal.showModal();
}
function create(){
 activeId='';
 const choices=state.lots.filter(l=>l.enabled);
 if(!choices.length)return dialog('Нет активных лотов','<p>Включите хотя бы один номинал в разделе «Лоты и лимиты».</p>');
 dialog('Тестовый заказ',`<form id="create" class="stack"><input type="hidden" name="key" value="${uid()}">
 <label>Покупатель<input name="buyer" value="Guest_${uid().slice(0,4)}" maxlength="24" required></label>
 <label>Номинал<select name="amount">${choices.map(l=>`<option value="${l.amount}" ${l.amount===1000000?'selected':''}>${num(l.amount)} кр. · ${rub(l.price)}</option>`).join('')}</select></label>
 <label class="check"><input type="checkbox" name="auto" checked>Автоматически ответить за покупателя</label>
 <div class="note">Снимите галочку, чтобы пройти диалог вручную. Платёж и перевод имитируются. Деньги не списываются.</div>
 <button class="primary" type="submit">Имитировать оплату ${icon('arrow',17)}</button></form>`)
}
let threadHash='';
async function showOrder(id,first=false){
 if(first){activeId=id;threadHash=''}
 const t=await api('thread?id='+encodeURIComponent(id));
 if(id!==activeId)return;
 const o=t.order,c=state.settings,wants=['nick','confirm','balance','verify'].includes(o.status);
 let note='';
 if(o.status==='queued'||o.status==='sending'){
   if(!c.running)note='Симуляция на паузе.';
   else if(!c.delivery)note='Автовыдача выключена.';
   else if(o.status==='queued')note='Ожидаем игрока со свободным балансом от '+num(c.reserve+Math.ceil(o.amount*100/(100-o.fee)))+' кр.';
 }
 const hash=JSON.stringify([t,note]);
 if(hash===threadHash&&!first)return;
 threadHash=hash;
 dialog(id,`<div class="between"><b>${esc(o.buyer)} · ${rub(o.price)}</b>${status(o)}</div>
 <div>${progress(o)}<small>Выдано кредитов · списано с комиссией ${num(o.spent)}</small></div>
 <div class="chat">${t.messages.map(m=>`<div class="bubble ${m.author}"><small>${m.author==='buyer'?'Покупатель':'Трефа'} · ${stamp(m.ts)}</small>${esc(m.body)}</div>`).join('')}</div>
 ${wants?`<form id="reply" class="row"><input type="hidden" name="key" value="${uid()}"><input name="text" aria-label="Ответ покупателя" autocomplete="off" placeholder="Ответ покупателя" maxlength="48" required><button class="primary" type="submit" aria-label="Отправить">${icon('send')}</button></form>`:''}
 ${note?`<p>${note}</p>`:''}
 ${o.status==='review'?`<div class="note">Уже учтено ${num(o.delivered)} кр. Повторно они не спишутся. Проверьте сумму перед продолжением.</div>
 <div class="between"><button class="danger" data-act="finish" data-value="${o.delivered}">Закрыть остаток</button><button class="primary" data-act="resume" data-value="${o.delivered}">Продолжить</button></div>`:''}
 <div class="between">
 ${!['done','cancelled','review'].includes(o.status)?`<button class="danger" data-act="cancel">${o.delivered?'Остановить для сверки':'Отменить заказ'}</button>`:'<small>Тестовая запись</small>'}
 ${note&&!c.running?'<button class="primary" data-act="start">Запустить</button>':note&&!c.delivery?'<button class="primary" data-act="delivery">Включить выдачу</button>':'<button class="outline" data-act="close">Закрыть</button>'}</div>`);
 const chat=$('.chat');chat.scrollTop=chat.scrollHeight;$('#reply input[name=text]')?.focus()
}
async function refresh(force=false){
 const fresh=await api('state');
 if(shuttingDown)return;
 state=fresh;$('#online').textContent='Локальный сервер';$('.local').classList.remove('down');
 render(force);
 if(activeId&&modal.open)await showOrder(activeId);
}
let shuttingDown=false;
async function poll(){
 if(locked||polling||shuttingDown)return;polling=true;
 try{await refresh()}catch(e){$('#online').textContent='Нет связи';$('.local').classList.add('down');$('#alert').hidden=false;$('#alert').textContent='Нет связи с панелью. Проверьте сервер и обновите страницу.'}finally{polling=false}
}
async function perform(fn){
 if(locked)return;locked=true;
 try{await fn()}catch(e){error(e)}finally{locked=false}
}
const set=(action,enabled,id)=>api('control',{action,enabled,id});
$('#run').onclick=()=>perform(async()=>{await set('running',!state.settings.running);await refresh()});
modal.onclose=()=>{activeId='';threadHash=''};
window.addEventListener('hashchange',()=>{modal.close();if(state&&!shuttingDown)render(true)});
document.addEventListener('click',e=>{
 const el=e.target.closest('[data-act]');if(!el||!state)return;
 const {act,id,key,value}=el.dataset;
 if(act==='close'){modal.close();return}
 perform(async()=>{
  if(act==='create')return create();
  if(act==='shutdown'){
   if(!confirm('Остановить сервер Трефы и Telegram-бота? Телефон останется в аренде. Для запуска снова откройте Connect.cmd.'))return;
   await api('shutdown',{confirm:true});
   shuttingDown=true;
   document.body.innerHTML='<main class="pad"><h2>Сервер остановлен</h2><p>Для нового запуска откройте Connect.cmd.</p></main>';
   return;
  }
  if(act==='phone')return openPhone(cache.phones[Number(id)]);
  if(act==='topup')return dialog('Добавить тестовые кредиты',`<form id="topup" class="stack">
    <input type="hidden" name="key" value="${uid()}">
    <label>Виртуальный игрок<select name="deviceId">${state.devices.map(d=>`<option value="${d.id}">${esc(d.name)} · ${num(d.balance)} кр.</option>`).join('')}</select></label>
    ${field('amount','Сумма, кр.',1000000,1,10000000)}
    <div class="note">Меняется только тестовый баланс. Пополнение не учитывается как выигрыш.</div>
    <button class="primary" type="submit">Добавить в симуляцию</button></form>`);
  if(act==='filter'){filter=key;return render(true)}
  if(act==='open')return showOrder(id,true);
  if(act==='switch')await set(key,el.getAttribute('aria-checked')!=='true',Number(id));
  if(act==='start')await set('running',true);
  if(act==='delivery')await set('delivery',true);
  if(act==='cancel')await api('control',{action:'cancel',id:activeId});
  if(['resume','finish'].includes(act))await api('control',{action:'reconcile',id:activeId,delivered:Number(value),resume:act==='resume'});
  if(act==='sync'){
   const label=el.textContent;el.disabled=true;el.textContent='Загрузка…';
   try{cache[key]=await api(key,{});toast('Данные обновлены')}finally{el.textContent=label;el.disabled=false}
  }
  if(act==='csv'){
   const r=await fetch('/api/export',{headers});if(!r.ok)throw Error('Не удалось получить файл');
   const a=document.createElement('a');a.href=URL.createObjectURL(await r.blob());a.download='trefa-demo.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);return;
  }
  await refresh();
 })
});
document.addEventListener('input',e=>{
 if(e.target.form?.id!=='limits')return;
 const form=new FormData(e.target.form);
 document.querySelectorAll('tr[data-size]').forEach(r=>{
   const n=Number(r.dataset.size);
   r.cells[1].textContent=rub(Math.round(Number(form.get('rate'))*100*n/1e6));
   r.cells[2].textContent=num(Math.ceil(n*100/(100-Number(form.get('fee')))));
 })
});
document.addEventListener('submit',e=>{
 e.preventDefault(); const f=new FormData(e.target);
 perform(async()=>{
 if(e.target.id==='create'){
  const r=await api('order',{key:f.get('key'),amount:Number(f.get('amount')),buyer:f.get('buyer').trim(),auto:f.has('auto')});
  await refresh(); await showOrder(r.id,true);
 }else if(e.target.id==='topup'){
  await api('control',{action:'topup',key:f.get('key'),amount:Number(f.get('amount')),id:Number(f.get('deviceId'))});
  modal.close();await refresh();toast('Тестовый баланс пополнен')
 }else if(e.target.id==='reply'){
  await api('reply',{id:activeId,key:f.get('key'),text:f.get('text')});await refresh()
 }else if(e.target.id==='limits'){
  const p={action:'settings',lots:f.getAll('lot').map(Number)};
  for(const key of ['rate','stake','fee','reserve','limit'])p[key]=Number(f.get(key));
  p.rate=Math.round(p.rate*100);
  await api('control',p);await refresh(true);toast('Настройки сохранены')
 }
 })
});
function clock(){if(!shuttingDown)$('#clock').textContent=new Date().toLocaleString('ru-RU',{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'})}
clock();setInterval(clock,10000);poll();setInterval(poll,1300);
