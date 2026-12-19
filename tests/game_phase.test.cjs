'use strict';
// No DOM, device or private screenshots required.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const panel = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/phone.js'),'utf8'),panel);
const pixels = new Uint8ClampedArray(216*444*4);
function fill(x,y,w,h,rgb) {
  for(let j=y;j<y+h;j++) for(let i=x;i<x+w;i++) pixels.set(rgb,4*(216*j+i));
}
function phase(){return panel.gamePhase(pixels,216,444)}
assert.equal(phase(),'unknown');
const red=[190,40,44], white=[255,255,255], teal=[16,130,124];
fill(17,188,181,68,white);
fill(64,232,35,13,teal);
fill(110,232,78,13,teal);
assert.equal(phase(),'unknown');
fill(94,59,28,16,red);
assert.equal(phase(),'auth');
pixels.fill(0);
fill(94,59,28,16,red);
fill(25,227,16,17,red);
fill(20,365,176,59,white);
fill(78,406,61,14,[0,80,240]);
assert.equal(phase(),'hms');
pixels.fill(0);
fill(94,59,28,16,red);
fill(95,370,26,16,red);
fill(5,35,22,359,white);
assert.equal(phase(),'loading');
assert.equal(panel.gamePhase(pixels,444,216),'unknown');
assert.equal(panel.gameReport(null),'');
assert.equal(panel.gameReport({phase:'table',report:'Рука  7♦\nСтол  6♠'}),'Рука  7♦\nСтол  6♠');
assert.equal(panel.gameReport({phase:'table',report:42}),'');
assert.match(panel.gameReport({phase:'setup'}),/Раздача ещё не началась/);
assert.equal(panel.gameReport({phase:'unknown',credits:4999,coins:25}),'');
assert.match(panel.gameReport({phase:'registration'}),/Регистрация/);
assert.match(panel.gameReport({phase:'profile',credits:4999,coins:25}),/4\s?999 · Монеты 25/);
assert.match(panel.gameReport({phase:'profile',credits:0,coins:0}),/Кредиты 0 · Монеты 0/);
for(const coins of [undefined, -1, 0.1, '12', NaN]){
  assert.match(panel.gameReport({phase:'profile',credits:4999,coins}),/Не удалось/);
}
console.log('Screen-state tests passed');
