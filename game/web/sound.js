// Local Web Audio score and arena effects. No asset requests or autoplay.
const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const pan = x => clamp((x - 1500) / 1950, -.85, .85);
const pitch = n => 440 * 2 ** ((n - 69) / 12);
const floor = .00001;

export class Sound {
  constructor() {
    this.sfx = true;
    this.music = false;
    this.volume = .65;
    this.beat = 0;
    this.lastCue = new Map();
    this.visibility = () => {
      if (!this.ctx) return;
      this.previous = null;
      this.active = false;
      this.mix();
      if (document.hidden) this.ctx.suspend().catch(() => {});
      else this.ctx.resume().catch(() => {});
    };
  }

  unlock() {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context || this.disabled) return;
    if (!this.ctx) {
      try {
        this.ctx = new Context({ latencyHint: "interactive" });
        this.build();
        document.addEventListener("visibilitychange", this.visibility);
      } catch {
        this.disabled = true;
        this.ctx?.close().catch(() => {});
        this.ctx = null;
        return;
      }
    }
    if (this.ctx.state !== "running" && !document.hidden)
      return this.ctx.resume().catch(() => {});
  }

  configure({ sfx = this.sfx, music = this.music, volume = this.volume } = {}) {
    this.sfx = !!sfx;
    this.music = !!music;
    if (Number.isFinite(volume)) this.volume = clamp(volume);
    this.mix();
  }

  gain(to, level = 0) {
    const g = this.ctx.createGain();
    g.gain.value = level;
    g.connect(to);
    return g;
  }

  build() {
    const c = this.ctx, sr = c.sampleRate;
    const limiter = c.createDynamicsCompressor();
    limiter.threshold.value = -15;
    limiter.knee.value = 10;
    limiter.ratio.value = 5;
    limiter.attack.value = .003;
    limiter.release.value = .19;
    limiter.connect(c.destination);
    this.master = this.gain(limiter);
    this.fx = this.gain(this.master);
    this.live = this.gain(this.fx);
    this.track = this.gain(this.master);
    // Early stadium reflections and a soft diffuse stereo tail.
    const room = c.createConvolver();
    const impulse = c.createBuffer(2, Math.ceil(sr * .85), sr);
    for (let k = 0; k < 2; k++) {
      const d = impulse.getChannelData(k);
      for (let i = Math.floor(sr * .025); i < d.length; i++)
        d[i] = (Math.random() * 2 - 1) * .12 * (1 - i / d.length) ** 4;
      for (const t of [.034, .055, .083, .113]) d[Math.floor(sr * (t + k * .007))] += .8;
    }
    room.buffer = impulse;
    room.connect(this.master);
    this.fx.connect(this.gain(room, .17));
    this.track.connect(this.gain(room, .11));
    this.noise = c.createBuffer(1, sr * 2, sr);
    const data = this.noise.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    this.motors = [0, 1].map(k => {
      const p = c.createStereoPanner();
      p.connect(this.live);
      const amp = this.gain(p);
      const rotor = c.createOscillator();
      rotor.type = "triangle";
      rotor.connect(this.gain(amp, .65));
      rotor.start();
      const gear = c.createOscillator();
      gear.connect(this.gain(amp, .15));
      gear.start();
      const rubber = this.air(460, .65);
      rubber.filter.connect(this.gain(amp, 1.15));
      rubber.src.loop = true;
      rubber.src.start(0, k * .72);
      return { p, amp, rotor, gear, filter: rubber.filter };
    });
    for (const side of [-1, 1]) {
      const bed = this.air(525 + side * 85, .7);
      bed.filter.connect(this.output(this.live, side * .7, .013));
      bed.src.loop = true;
      bed.src.start(0, .5 + side * .38);
    }
    this.lastImpact = -1;
    this.active = false;
    this.mix();
  }

  mix() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    this.master.gain.setTargetAtTime(document.hidden ? 0 : this.volume, now, .012);
    this.fx.gain.setTargetAtTime(this.sfx ? 1 : 0, now, .012);
    this.live.gain.setTargetAtTime(this.active ? 1 : 0, now, .022);
    this.track.gain.setTargetAtTime(this.music && this.active ? .8 : 0, now, .045);
  }

  output(bus, pos, amount) {
    const p = this.ctx.createStereoPanner();
    p.pan.value = pos;
    p.connect(bus);
    return this.gain(p, amount);
  }

  air(freq, q) {
    const src = this.ctx.createBufferSource();
    src.buffer = this.noise;
    const filter = this.ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.value = freq;
    filter.Q.value = q;
    src.connect(filter);
    return { src, filter };
  }

  note(bus, t, freq, dur, level, pos = 0, type = "sine", end = freq, attack = .005) {
    const g = this.output(bus, pos, 0);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(level, t + attack);
    g.gain.exponentialRampToValueAtTime(floor, t + dur);
    const osc = this.ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t);
    if (freq !== end) osc.frequency.exponentialRampToValueAtTime(end, t + dur * .43);
    osc.connect(g);
    osc.start(t);
    osc.stop(t + dur + .01);
  }

  burst(bus, t, freq, dur, level, pos = 0, attack = .004, q = .85) {
    const g = this.output(bus, pos, 0);
    const { src, filter } = this.air(freq, q);
    filter.connect(g);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(level, t + attack);
    g.gain.exponentialRampToValueAtTime(floor, t + dur);
    src.start(t, Math.random() * .3);
    src.stop(t + dur);
  }

  cue(type, team = 0) {
    if (!this.ctx || !this.sfx || document.hidden) return;
    const t = this.ctx.currentTime;
    if (t - (this.lastCue.get(type) ?? -2) < (type === "hover" ? .085 : .042)) return;
    this.lastCue.set(type, t);
    const bus = this.fx;
    const pos = team === 0 ? -.33 : .33;
    const chime = (notes, step, length, level, side = 0) => {
      notes.forEach((n, i) => {
        this.note(bus, t + i * step, pitch(n), length, level, side, "triangle");
        this.note(bus, t + i * step, pitch(n + 12) * 1.002, length * .62, level * .27, side);
      });
    };
    switch (type) {
      case "hover": this.note(bus, t, 920, .055, .044); break;
      case "click":
        this.burst(bus, t, 1820, .07, .11);
        this.note(bus, t, 670, .09, .09, 0, "sine", 390); break;
      case "start":
        this.burst(bus, t, 900, .69, .18, 0, .29);
        chime([50, 57, 62], .072, .55, .13); break;
      case "tick": chime([69], 0, .19, .14); break;
      case "go":
        chime([74, 81], .035, .52, .16);
        this.note(bus, t, 168, .51, .36, 0, "sine", 44); break;
      case "lost": chime([64, 57], .075, .32, .11, pos); break;
      case "score": case "win": case "gold": {
        const win = type === "win", gold = type === "gold";
        const notes = win ? [50, 57, 62, 66, 69, 74, 81] : gold ? [57, 60, 64, 69] : [69, 74, 78];
        chime(notes, win ? .106 : .074, win ? 1.25 : .68, .15, gold || win ? 0 : pos);
        this.note(bus, t, 146, .6, .23, 0, "sine", 55);
        for (const k of [-1, 1]) {
          this.burst(bus, t + .03, 700 + k * 110, win ? 1.88 : 1.14, .21, k * .81, .19);
          this.burst(bus, t + .12, 1440, win ? 1.7 : .83, .09, k * .57, .14);
        }
        break;
      }
      case "pause": chime([69, 64], .054, .2, .092); break;
      case "alert": chime([71, 71], .14, .18, .124); break;
    }
  }

  rhythm(t, tense) {
    if (!this.music || !this.active) return;
    if (!(this.next >= t - .04)) this.next = t + .01;
    const bus = this.track;
    while (this.next < t + .125) {
      const i = this.beat++ % 64, j = i % 16, bar = i >> 4;
      const root = [38, 34, 41, 36][bar];
      const chord = [[0, 3, 7, 14], [0, 4, 7, 11], [0, 4, 7, 14], [0, 4, 7, 12]][bar];
      const at = this.next;
      this.next += 15 / (tense ? 126 : 110);
      if (!(j % 4) || (tense && j === 14)) this.note(bus, at, 135, .34, .29, 0, "sine", 49);
      if (j === 4 || j === 12) {
        this.burst(bus, at, 1730, .23, .18);
        this.burst(bus, at + .012, 2600, .14, .09, .28);
        this.note(bus, at, 222, .13, .092, 0, "sine", 152);
      }
      if (j % 4 === 2 || (tense && j % 2))
        this.burst(bus, at, 6400, j % 2 ? .06 : .13, j % 2 ? .021 : .052, (j % 8 - 3) * .1);
      if ([0, 3, 6, 8, 11, 14].includes(j))
        this.note(bus, at, pitch(root + (j === 11 ? 12 : 0)), .43, .149, 0, "triangle");
      if (j === 0) chord.forEach((n, k) =>
        this.note(bus, at, pitch(root + 12 + n), 2.13, .034, k * .26 - .39, "triangle", pitch(root + 12 + n) * 1.004, .25));
      if ([2, 6, 9, 14].includes(j) || (tense && j === 12)) {
        const f = pitch(root + 24 + chord[(j + bar) % 4]);
        this.note(bus, at, f, .52, .066, .38);
        this.note(bus, at + .187, f, .45, .022, -.54);
      }
    }
  }

  // Edge-triggered contacts. A cluster makes one layered clack, not 32 voices.
  contacts(s, t) {
    const a = s.pieces, b = this.previous;
    this.previous = a.map(p => [p[0], p[1]]);
    if (!b || b.length !== a.length || t - this.lastImpact < .052) return;
    const gap = (d, e) => Math.hypot(Math.max(0, Math.abs(d[0] - e[0]) - 150),
                                    Math.max(0, Math.abs(d[1] - e[1]) - 150));
    const wall = p => Math.min(p[0], p[1], 3000 - p[0], 2000 - p[1]);
    const separation = cars => Math.max(Math.abs(cars[0][0] - cars[1][0]),
                                         Math.abs(cars[0][1] - cars[1][1]));
    // Low chassis transients are distinct from the sharper disc impacts.
    const thud = (x, speed) => {
      const strength = clamp(speed / 13), pos = pan(x);
      this.note(this.live, t, 188, .235, .09 + strength * .14, pos, "triangle", 66);
      this.burst(this.live, t, 820, .152, .16 + strength * .21, pos);
      this.lastImpact = t;
    };
    const nearCars = separation(s.cars), prevCars = separation(this.lastCars);
    if (nearCars < 303 && prevCars >= 303 && prevCars - nearCars > 1.5)
      return thud((s.cars[0][0] + s.cars[1][0]) / 2, prevCars - nearCars);
    for (let k = 0; k < 2; k++) {
      const near = wall(s.cars[k]), prev = wall(this.lastCars[k]);
      if (near < 152.5 && prev >= 152.5 && prev - near > 1.5)
        return thud(s.cars[k][0], prev - near);
    }
    let strength = 0, location = 0, plate = false;
    const hit = (change, x, hard) => {
      if (change > strength) { strength = change; location = x; plate = hard; }
    };
    for (let i = 0; i < a.length; i++) {
      const d = a[i], prev = b[i];
      if (Math.hypot(d[0] - prev[0], d[1] - prev[1]) > 180) return;
      if (wall(d) <= 35 && wall(prev) > 35) hit(wall(prev) - wall(d), d[0], true);
      for (let k = 0; k < 2; k++) {
        const cm = gap(d, s.cars[k]), last = gap(prev, this.lastCars[k]);
        if (cm < 36 && last >= 36) hit(last - cm, d[0], true);
      }
      if (d[0] === prev[0] && d[1] === prev[1]) continue;
      for (let j = 0; j < a.length; j++) {
        if (i === j || Math.abs(a[j][0] - d[0]) > 70) continue;
        const near = Math.hypot(d[0] - a[j][0], d[1] - a[j][1]);
        if (near > 69) continue;
        const far = Math.hypot(prev[0] - b[j][0], prev[1] - b[j][1]);
        if (far > 69) hit(far - near, d[0], false);
      }
    }
    if (strength < .35) return;
    this.lastImpact = t;
    const f = (plate ? 495 : 835) * (.89 + .22 * Math.random());
    const v = .05 + .14 * clamp(strength / 9), p = pan(location);
    this.burst(this.live, t, f * 2.7, .081, v, p, .0015);
    this.note(this.live, t, f, .082, v, p, "sine", f * .87, .001);
    this.note(this.live, t, f * 1.73, .047, v * .42, p, "sine", f * 1.68, .001);
    if (plate) this.note(this.live, t, 170, .133, v * .62, p, "sine", 104);
  }

  update(state, playing) {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    const active = !!(playing && state?.cars?.length >= 2 && state.phase !== "finished" && !document.hidden);
    if (active !== this.active) {
      this.active = active;
      this.previous = null;
      this.mix();
    }
    if (!active) return;
    this.rhythm(t, state.phase === "gold" || state.remaining < 20);
    if (!this.sfx) { this.previous = null; return; }
    if (state.round !== this.round || state.resetCount !== this.resetCount ||
        Math.abs(this.remaining - state.remaining) > .3) this.previous = null;
    this.round = state.round;
    this.resetCount = state.resetCount;
    this.remaining = state.remaining;
    if (state.pieces) this.contacts(state, t);
    this.lastCars = state.cars.map(car => [car[0], car[1]]);
    if (t - this.lastMotor < .027) return;
    this.lastMotor = t;
    this.motors.forEach((m, k) => {
      const [x, , vx, vy] = state.cars[k];
      const v = clamp(Math.hypot(vx || 0, vy || 0) / 650);
      m.p.pan.setTargetAtTime(pan(x), t, .045);
      m.rotor.frequency.setTargetAtTime(65 + k * 9 + v * 103, t, .065);
      m.gear.frequency.setTargetAtTime(192 + k * 17 + v * 220, t, .085);
      m.filter.frequency.setTargetAtTime(210 + v * 750, t, .06);
      m.amp.gain.cancelScheduledValues(t);
      m.amp.gain.setTargetAtTime(.067 * v, t, .052);
      m.amp.gain.setTargetAtTime(0, t + .16, .039);
    });
  }

  dispose() {
    document.removeEventListener("visibilitychange", this.visibility);
    this.ctx?.close().catch(() => {});
    this.ctx = null;
  }
}
