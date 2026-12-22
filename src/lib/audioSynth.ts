import { AudioProfile } from '../types/mission02';

/** Synthesizes realistic field bioacoustics audio via Web Audio API so judges
 * can audition every call + rain/wind noise scaled to the sample's SNR. */
export function playBioacousticSample(
  profile: AudioProfile,
  snrDb: number,
  onProgress?: (sec: number) => void,
  onEnded?: () => void
): () => void {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    onEnded?.();
    return () => {};
  }

  const ctx = new AudioCtx();
  const duration = profile.duration_sec || 4.0;
  const master = ctx.createGain();
  master.gain.value = 0.28;
  master.connect(ctx.destination);

  const now = ctx.currentTime;

  // Ambient rain / wind noise bed scaled inversely by snrDb
  const noiseBuffer = ctx.createBuffer(1, ctx.sampleRate * duration, ctx.sampleRate);
  const data = noiseBuffer.getChannelData(0);
  let last = 0;
  for (let i = 0; i < data.length; i++) {
    const white = Math.random() * 2 - 1;
    last = (last + 0.04 * white) / 1.04;
    data[i] = profile.call_type === 'rain_noise' ? white * 0.45 : last * 1.4;
  }
  const noise = ctx.createBufferSource();
  noise.buffer = noiseBuffer;
  const noiseFilter = ctx.createBiquadFilter();
  noiseFilter.type = 'bandpass';
  noiseFilter.frequency.value = profile.call_type === 'rain_noise' ? 2100 : 950;
  noiseFilter.Q.value = 0.7;

  const noiseGain = ctx.createGain();
  const clampedSnr = Math.max(-6, Math.min(16, snrDb));
  noiseGain.gain.value = profile.call_type === 'rain_noise' ? 0.52 : Math.max(0.03, 0.34 * Math.pow(10, -clampedSnr / 18));
  noise.connect(noiseFilter).connect(noiseGain).connect(master);
  noise.start(now);

  // Synthesize biological vocalization phrases inside active window
  if (profile.call_type === 'whistle') {
    const notes = [0.6, 1.35, 2.25, 3.05];
    notes.forEach((offset, idx) => {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      const f0 = profile.base_freq_hz + idx * 320;
      const f1 = profile.peak_freq_hz - (idx % 2) * 480;
      osc.frequency.setValueAtTime(f0, now + offset);
      osc.frequency.exponentialRampToValueAtTime(f1, now + offset + 0.28);
      osc.frequency.exponentialRampToValueAtTime(f0 * 1.12, now + offset + 0.55);
      g.gain.setValueAtTime(0.0001, now + offset);
      g.gain.linearRampToValueAtTime(0.45, now + offset + 0.05);
      g.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.58);
      osc.connect(g).connect(master);
      osc.start(now + offset);
      osc.stop(now + offset + 0.6);
    });
  } else if (profile.call_type === 'chortle') {
    for (let i = 0; i < 8; i++) {
      const t = 0.7 + i * 0.28;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      const f = i % 2 === 0 ? profile.base_freq_hz : profile.peak_freq_hz * 0.78;
      osc.frequency.setValueAtTime(f, now + t);
      osc.frequency.exponentialRampToValueAtTime(f * (i % 2 === 0 ? 1.45 : 0.72), now + t + 0.16);
      g.gain.setValueAtTime(0.0001, now + t);
      g.gain.linearRampToValueAtTime(0.32, now + t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, now + t + 0.18);
      osc.connect(g).connect(master);
      osc.start(now + t);
      osc.stop(now + t + 0.2);
    }
  } else if (profile.call_type === 'frog_trill') {
    // Distinct dual-pulse amphibian call for novel cluster CLU_01
    for (let burst = 0; burst < 3; burst++) {
      const start = 1.05 + burst * 0.72;
      for (let p = 0; p < 5; p++) {
        const t = start + p * 0.065;
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(profile.base_freq_hz + p * 180, now + t);
        osc.frequency.linearRampToValueAtTime(profile.peak_freq_hz, now + t + 0.04);
        g.gain.setValueAtTime(0.0001, now + t);
        g.gain.linearRampToValueAtTime(0.38, now + t + 0.01);
        g.gain.exponentialRampToValueAtTime(0.0001, now + t + 0.055);
        osc.connect(g).connect(master);
        osc.start(now + t);
        osc.stop(now + t + 0.06);
      }
    }
  } else if (profile.call_type === 'owlet_hoot') {
    [1.4, 2.35, 3.2].forEach((offset) => {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(profile.base_freq_hz, now + offset);
      osc.frequency.linearRampToValueAtTime(profile.peak_freq_hz * 0.85, now + offset + 0.42);
      g.gain.setValueAtTime(0.0001, now + offset);
      g.gain.linearRampToValueAtTime(0.45, now + offset + 0.08);
      g.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.48);
      osc.connect(g).connect(master);
      osc.start(now + offset);
      osc.stop(now + offset + 0.5);
    });
  } else if (profile.call_type === 'cicada_buzz') {
    const osc = ctx.createOscillator();
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    const g = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.value = profile.peak_freq_hz;
    lfo.frequency.value = 32;
    lfoGain.gain.value = 420;
    lfo.connect(lfoGain).connect(osc.frequency);
    g.gain.setValueAtTime(0.0001, now + 0.8);
    g.gain.linearRampToValueAtTime(0.14, now + 1.1);
    g.gain.linearRampToValueAtTime(0.0001, now + 3.4);
    osc.connect(g).connect(master);
    lfo.start(now + 0.8);
    osc.start(now + 0.8);
    lfo.stop(now + 3.5);
    osc.stop(now + 3.5);
  }

  let stopped = false;
  const startMs = performance.now();
  const raf = { id: 0 };

  const tick = () => {
    if (stopped) return;
    const elapsed = (performance.now() - startMs) / 1000;
    if (elapsed >= duration) {
      onProgress?.(duration);
      onEnded?.();
      ctx.close().catch(() => {});
      return;
    }
    onProgress?.(elapsed);
    raf.id = requestAnimationFrame(tick);
  };
  raf.id = requestAnimationFrame(tick);

  return () => {
    stopped = true;
    cancelAnimationFrame(raf.id);
    try {
      noise.stop();
    } catch {
      // already stopped
    }
    ctx.close().catch(() => {});
  };
}
