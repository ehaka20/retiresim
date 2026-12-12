(function (root) {
  if (root.__rsLiveFormat) return;
  root.__rsLiveFormat = true;
  var doc = root.document;
  var busy = false;

  function isNumberBox(el) {
    return el && el.tagName === 'INPUT' && el.type === 'text' && el.closest('[class*="__text"]');
  }

  // Commas in the whole part, at most two decimals, only digits, one dot, optional leading minus.
  function pretty(raw, finishing) {
    var neg = raw.trim().charAt(0) === '-';
    var s = raw.replace(/[^0-9.]/g, '');
    var dot = s.indexOf('.');
    var whole = dot === -1 ? s : s.slice(0, dot);
    var frac = dot === -1 ? null : s.slice(dot + 1).replace(/\./g, '').slice(0, 2);
    whole = whole.replace(/^0+(?=\d)/, '').replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    if (finishing && frac !== null) {
      if (whole === '') whole = '0';
      if (frac === '') frac = null; else while (frac.length < 2) frac += '0';
    }
    var out = whole + (frac !== null ? '.' + frac : '');
    return (neg && out !== '' ? '-' : '') + out;
  }

  function write(el, value) {
    var setter = Object.getOwnPropertyDescriptor(root.HTMLInputElement.prototype, 'value').set;
    busy = true;
    try {
      setter.call(el, value);
      el.dispatchEvent(new root.Event('input', { bubbles: true }));
    } finally { busy = false; }
  }

  doc.addEventListener('input', function (e) {
    var el = e.target;
    if (busy || !isNumberBox(el)) return;
    var caret = el.selectionStart;
    var before = el.value.slice(0, caret).replace(/[^0-9.]/g, '').length;
    var next = pretty(el.value, false);
    if (next === el.value) return;
    write(el, next);
    var pos = 0, seen = 0;
    while (pos < next.length && seen < before) { if (/[0-9.]/.test(next.charAt(pos))) seen++; pos++; }
    try { el.setSelectionRange(pos, pos); } catch (err) {}
  }, true);

  doc.addEventListener('focusout', function (e) {
    var el = e.target;
    if (busy || !isNumberBox(el)) return;
    var next = pretty(el.value, true);
    if (next !== el.value) write(el, next);
  }, true);
})(window.parent && window.parent.document ? window.parent : window);
