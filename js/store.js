/* Local closet storage (IndexedDB). Everything stays on this device. */
(function () {
  'use strict';
  var M = window.M = window.M || {};
  var DB = 'mirrored', STORE = 'items', db = null, mem = {}, persistent = false;

  function open() {
    return new Promise(function (res) {
      try {
        var rq = indexedDB.open(DB, 1);
        rq.onupgradeneeded = function () { rq.result.createObjectStore(STORE, { keyPath: 'id' }); };
        rq.onsuccess = function () { db = rq.result; persistent = true; res(true); };
        rq.onerror = rq.onblocked = function () { res(false); };
      } catch (e) { res(false); }
    });
  }
  function tx(mode) { return db.transaction(STORE, mode).objectStore(STORE); }
  function wrap(rq) { return new Promise(function (res, rej) { rq.onsuccess = function () { res(rq.result); }; rq.onerror = function () { rej(rq.error); }; }); }

  M.store = {
    init: open,
    persistent: function () { return persistent; },
    all: function () {
      if (!db) return Promise.resolve(Object.keys(mem).map(function (k) { return mem[k]; }));
      return wrap(tx('readonly').getAll());
    },
    put: function (rec) {
      if (!db) { mem[rec.id] = rec; return Promise.resolve(); }
      return wrap(tx('readwrite').put(rec));
    },
    del: function (id) {
      if (!db) { delete mem[id]; return Promise.resolve(); }
      return wrap(tx('readwrite').delete(id));
    },
    clear: function () {
      if (!db) { mem = {}; return Promise.resolve(); }
      return wrap(tx('readwrite').clear());
    }
  };
})();
