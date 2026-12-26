/* Hero: a parking lot drawn in road markings (illustration, not recorded data).
   The lot drifts past; every corner and slot is staged by where it is on screen,
   so the loop has no reset and any frame shows the whole method.
   Rules follow the paper: an Out point pairs with an Out point whose direction
   faces it along the line between them, then each Out point pairs with an In
   point on its own line, and the four points form the slot. */
(function () {
  var canvas = document.getElementById('lot');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d'), stage = canvas.parentNode;
  var button = document.getElementById('toggle');
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');

  var W = 128, L = 268, R = Math.SQRT1_2;       // slot width and length, 45 degrees
  var U = [-R, R], V = [R, R];                  // towards the lane, across the slot
  var P = 2 * R * W, LOOP = 3 * P;              // row period, seamless loop length
  var LANE = 296, DEPTH = 122, LONG = 1.5 * P;  // parallel strip
  var SPEED = 34, TILT = -24 * Math.PI / 180;
  var GROUND = '#3f5876', PAINT = '#b4c0cc', WHITE = '#ffffff', MARK = '#ffd23f', RING = '#2c4059';
  var DEFAULT_T = 3.1;

  function add(p, d, k) { return [p[0] + d[0] * k, p[1] + d[1] * k]; }
  function ease(x) { x = x < 0 ? 0 : x > 1 ? 1 : x; return 1 - Math.pow(1 - x, 3); }
  function line(a, b, color, width, cap) {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = cap || 'butt';
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  function neg(d) { return [-d[0], -d[1]]; }

  // Everything whose along-lane position can be on screen, for a given drift.
  function build(shift, from, to) {
    var slots = [], points = [], j, n;
    for (j = Math.floor((from - shift) / P) - 3; j * P + shift < to; j++) {
      var a = [j * P + shift, 0], b = add(a, V, W);
      var ia = add(a, U, -L), ib = add(b, U, -L);
      slots.push({ out: [a, b], inn: [ia, ib], row: [add(a, U, W), ia] });
      points.push({ p: a, d: [U, neg(U), V], out: 1 }, { p: b, d: [neg(U), neg(V)], out: 1 },
                  { p: ia, d: [U, V] }, { p: ib, d: [U, neg(U), neg(V)] });
    }
    for (n = Math.floor((from - shift) / LONG) - 2; n * LONG + shift < to; n++) {
      var c = [n * LONG + shift, LANE], e = [c[0] + LONG, LANE];
      var ic = [c[0], LANE + DEPTH], ie = [e[0], LANE + DEPTH];
      slots.push({ out: [c, e], inn: [ic, ie], strip: 1 });
      points.push({ p: c, d: [[1, 0], [-1, 0], [0, 1]], out: 1 }, { p: ic, d: [[1, 0], [-1, 0], [0, -1]] });
    }
    return { slots: slots, points: points };
  }

  function draw(w, h, t, view) {
    var k = view.k;
    ctx.fillStyle = GROUND; ctx.fillRect(0, 0, w, h);
    ctx.save();
    ctx.translate(view.x, view.y); ctx.rotate(TILT); ctx.scale(k, k);
    var reach = Math.hypot(w, h) / k, shift = (t * SPEED) % LOOP;
    var s = build(shift, -reach, reach), i;
    var start = view.start;                     // where a corner is first detected

    // Painted lines
    line([-reach, LANE], [reach, LANE], PAINT, 8);
    line([-reach, LANE + DEPTH], [reach, LANE + DEPTH], PAINT, 8);
    s.slots.forEach(function (q) {
      if (q.row) line(q.row[0], q.row[1], PAINT, 8, 'square');
      line(q.out[0], q.strip ? q.inn[0] : q.out[1], PAINT, 8, 'square');
      if (q.row) line(q.inn[0], q.inn[1], PAINT, 8, 'square');
    });

    // Pairs, then slots
    s.slots.forEach(function (q) {
      var x = q.out[0][0] - start;
      var fill = ease((x - 400) / 70), outs = ease((x - 165) / 60), ins = ease((x - 275) / 90);
      if (fill > 0) {
        ctx.fillStyle = 'rgba(255,255,255,' + (0.3 * fill) + ')';
        ctx.beginPath(); ctx.moveTo(q.out[0][0], q.out[0][1]); ctx.lineTo(q.out[1][0], q.out[1][1]);
        ctx.lineTo(q.inn[1][0], q.inn[1][1]); ctx.lineTo(q.inn[0][0], q.inn[0][1]); ctx.fill();
      }
      function meet(a, b, g) {                  // grows from both ends, as the facing arrows do
        if (g <= 0) return;
        if (g >= 1) return line(a, b, WHITE, 14);
        var d = [b[0] - a[0], b[1] - a[1]];
        line(a, add(a, d, g / 2), WHITE, 14); line(b, add(b, d, -g / 2), WHITE, 14);
      }
      meet(q.out[0], q.out[1], outs);
      meet(q.out[0], q.inn[0], ins); meet(q.out[1], q.inn[1], ins);
      if (fill > 0) { ctx.globalAlpha = fill; line(q.inn[0], q.inn[1], WHITE, 14); ctx.globalAlpha = 1; }
    });

    // Corner points and their directions
    s.points.forEach(function (c) {
      var x = c.p[0] - start, pop = ease(x / 22), grow = ease((x - 45) / 60) * (1 - ease((x - 520) / 90));
      if (pop <= 0) return;
      if (grow > 0) c.d.forEach(function (d) {
        var tip = add(c.p, d, 16 + 42 * grow), base = add(c.p, d, 16 + 42 * grow - 21 * grow), n = [-d[1], d[0]];
        line(add(c.p, d, 12), base, MARK, 7);
        var l = add(base, n, 12 * grow), r = add(base, n, -12 * grow);
        ctx.fillStyle = MARK; ctx.beginPath(); ctx.moveTo(tip[0], tip[1]);
        ctx.lineTo(l[0], l[1]); ctx.lineTo(r[0], r[1]); ctx.fill();
      });
      ctx.beginPath(); ctx.arc(c.p[0], c.p[1], 17 * pop, 0, 7); ctx.fillStyle = RING; ctx.fill();
      ctx.beginPath(); ctx.arc(c.p[0], c.p[1], 13 * pop, 0, 7); ctx.fillStyle = MARK; ctx.fill();
      if (!c.out) { ctx.beginPath(); ctx.arc(c.p[0], c.p[1], 6.5 * pop, 0, 7); ctx.fillStyle = RING; ctx.fill(); }
    });
    ctx.restore();
  }

  var w = 0, h = 0, t = DEFAULT_T, last = 0, raf = 0, seen = true;
  var playing = !reduce.matches, framing;
  var text = Array.prototype.slice.call(document.querySelectorAll('.title > *'));

  function view() {
    // `data-still` frames the lot alone; otherwise leave the top left clear for the title.
    if (stage.hasAttribute('data-still')) return { k: w / 1060, x: w * 0.5, y: h * 0.47, start: -555 };
    if (w >= 1000) {
      var v = { k: Math.max(w / 1440, 0.8), x: w * 0.57, y: h * 0.53, start: -640 }, top = stage.getBoundingClientRect();
      text.forEach(function (node) {            // lower the row until it clears every line of the title block
        var range = document.createRange(); range.selectNodeContents(node);
        Array.prototype.forEach.call(range.getClientRects(), function (b) {
          var x = b.right - top.left + 14, y = b.bottom - top.top + 10;
          v.y = Math.max(v.y, y + v.k * (L * R + 20) / Math.cos(TILT) - (x - v.x) * Math.tan(TILT));
        });
      });
      return v;
    }
    if (w >= 700) return { k: w / 1000, x: w * 0.5, y: h * 0.52, start: -490 };
    return { k: w / 660, x: w * 0.46, y: h * 0.52, start: -335 };
  }
  function paint() { draw(w, h, t, framing); }
  function size() {
    var r = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = r.width; h = r.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    framing = view();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); paint();
  }
  function frame(now) {
    raf = 0;
    t += Math.min((now - last) / 1000, 0.05); last = now;
    paint(); run();
  }
  function run() {
    if (playing && seen && !document.hidden) { if (!raf) raf = requestAnimationFrame(frame); }
    else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }
  function wake() { last = performance.now(); run(); }
  function label() { button.textContent = playing ? 'Pause' : 'Play'; }

  size(); label(); button.hidden = false; stage.classList.add('is-live');
  window.addEventListener('resize', size);
  button.addEventListener('click', function () { playing = !playing; label(); wake(); });
  reduce.addEventListener('change', function () { playing = !reduce.matches; label(); wake(); });
  document.addEventListener('visibilitychange', wake);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (e) { seen = e[e.length - 1].isIntersecting; wake(); }).observe(stage);
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(size);
  wake();

  var copy = document.getElementById('copy');
  if (copy && navigator.clipboard) {
    copy.hidden = false;
    copy.addEventListener('click', function () {
      navigator.clipboard.writeText(document.getElementById('bibtex').textContent).then(function () {
        copy.textContent = 'Copied'; setTimeout(function () { copy.textContent = 'Copy'; }, 1600);
      }, function () { copy.textContent = 'Select the text to copy'; });
    });
  }
})();
