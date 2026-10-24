// Text-to-speech with language/voice choice. Fails gracefully: without speechSynthesis or without
// any installed voice, available() is false and speak() returns false instead of throwing.

export class Speech {
  constructor(win = globalThis) {
    this.synth = win.speechSynthesis || null;
    this.Utterance = win.SpeechSynthesisUtterance || null;
    this.voiceURI = '';
    this.lang = 'en-IN';
    this.rate = 1;
  }

  supported() { return !!(this.synth && this.Utterance); }

  voices() {
    if (!this.supported()) return [];
    try { return this.synth.getVoices() || []; } catch { return []; }
  }

  available() { return this.voices().length > 0; }

  /** Voices for a language prefix ("en", "hi"), the chosen language first. */
  voicesFor(lang = '') {
    const pre = lang.split('-')[0].toLowerCase();
    return this.voices().filter((v) => !pre || (v.lang || '').toLowerCase().startsWith(pre))
      .sort((a, b) => (b.lang === lang) - (a.lang === lang) || a.name.localeCompare(b.name));
  }

  speak(text) {
    if (!text || !this.supported()) return false;
    const voices = this.voices();
    if (!voices.length) return false;
    try {
      this.synth.cancel();
      const u = new this.Utterance(text);
      const v = voices.find((x) => x.voiceURI === this.voiceURI) || this.voicesFor(this.lang)[0];
      if (v) { u.voice = v; u.lang = v.lang; } else u.lang = this.lang;
      u.rate = this.rate;
      this.synth.speak(u);
      return true;
    } catch { return false; }
  }

  /** Calls fn once the browser has loaded its voice list (some browsers load it asynchronously). */
  onVoices(fn) {
    if (!this.supported()) { fn(); return; }
    fn();
    try { this.synth.addEventListener?.('voiceschanged', fn); } catch { /* old browsers */ }
  }
}
