// Decorative layers only. The illustrations and their clocks belong to the page.
(() => {
  if (document.documentElement.hasAttribute("data-ai-motion")) return;
  document.documentElement.setAttribute("data-ai-motion", "");

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const visible = new Set();
  const layers = new Map();
  let frame;

  // Render a small dithered texture. CSS scales it without smoothing the pixels.
  function aurora(canvas) {
    const gl = canvas.getContext("webgl2", {
      alpha: true, antialias: false, premultipliedAlpha: false, powerPreference: "low-power",
    });
    if (!gl) return null;

    const program = gl.createProgram();
    function shader(type, code) {
      const stage = gl.createShader(type);
      gl.shaderSource(stage, code);
      gl.compileShader(stage);
      gl.attachShader(program, stage);
      gl.deleteShader(stage);
    }

    shader(gl.VERTEX_SHADER, `#version 300 es
      out vec2 uv;
      void main() {
        vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
        uv = vec2(p.x, 1. - p.y);
        gl_Position = vec4(2. * p - 1., 0., 1.);
      }`);
    shader(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec2 uv;
      uniform float t;
      out vec4 frag;

      vec3 palette(float x) {
        vec3 c = mix(vec3(.16,.72,1.), vec3(.38,.33,1.), smoothstep(.02,.34,x));
        c = mix(c, vec3(.85,.29,.85), smoothstep(.36,.56,x));
        c = mix(c, vec3(1.,.51,.30), smoothstep(.52,.69,x));
        c = mix(c, vec3(1.,.75,.31), smoothstep(.67,.74,x));
        c = mix(c, vec3(.39,.47,1.), smoothstep(.73,.91,x));
        return mix(c, vec3(.12,.80,.97), smoothstep(.91,1.04,x));
      }

      float bell(float x) { return exp(-x*x); }
      float bayer(vec2 p) {
        vec2 b = mod(floor(p), 2.);
        return mod(2.*b.x + 3.*b.y, 4.);
      }
      void main() {
        float x = uv.x, y = uv.y;
        float band = .12 + .118*sin(8.*x + t*.39) + .071*cos(15.*x - t*.51);
        float wave = .27 + .10*sin(10.*x + t*.28) + .11*cos(6.*x - t*.36);
        float a = bell((y-band)/.153), b = bell((y-wave)/.087);
        float light = .44*max(0., 1.-y*2.15) + .49*a + .41*b + .23*bell((y-wave+.093)/.026);
        vec3 c = palette(x + .05*sin(t*.32+x*5.) + .16*sin(y*6.+t*.4));
        vec2 p = gl_FragCoord.xy;
        float d = (4.*bayer(p) + bayer(p*.5) + .5)/16.;
        frag = vec4(mix(c, vec3(.05,.88,.88), .56*b), floor(light*6.+d)/6.);
      }`);

    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
    gl.useProgram(program);
    const time = gl.getUniformLocation(program, "t");
    const start = performance.now();
    let last = -Infinity;
    return (now, resize) => {
      if (!resize && now - last < 48) return;
      if (resize) {
        const pixel = canvas.clientWidth < 700 ? 2.5 : 3.35;
        canvas.width = Math.ceil(canvas.clientWidth / pixel);
        canvas.height = Math.ceil(canvas.clientHeight / pixel);
        gl.viewport(0, 0, canvas.width, canvas.height);
      }
      gl.uniform1f(time, reduced.matches ? 1.25 : 1.25 + (now - start) / 1000);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      last = now;
    };
  }

  function dotWipe(canvas, figure) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    const image = figure.querySelector("img");
    const start = performance.now();
    let clock, period, colors, w, h, step, x0, y0;

    if (image && !image.complete) {
      image.addEventListener("load", () => draw(performance.now(), true), { once: true });
    }
    return draw;

    function draw(now, resize) {
      if (resize) {
        const scale = Math.min(devicePixelRatio, 2);
        const bounds = canvas.getBoundingClientRect();
        w = bounds.width;
        h = bounds.height;
        if (!w || !h) return;
        canvas.width = Math.round(w * scale);
        canvas.height = Math.round(h * scale);
        ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
        colors = ctx.createLinearGradient(.15 * w, .45 * h, .85 * w, .55 * h);
        ["#2faae8", "#4f86ff", "#8055ed", "#e66aac", "#ff9545", "#7374f8", "#21b4d7"]
          .forEach((color, i) => colors.addColorStop(i / 6, color));

        // Follow the diagram's timeline, including staggered arrows and answers.
        clock = figure.getAnimations({ subtree: true }).find(a =>
          ["ai-draw", "ai-reveal", "ai-flow", "ai-prompt-answer"].includes(a.animationName)
        );
        period = clock?.effect.getTiming().duration ?? (image?.src.includes("overview.svg") ? 9000 : 7000);
        if (image) {
          if (!image.naturalWidth) return;
          // The welcome SVGs use a 13-unit pattern at (6,6). Self-animated
          // images are exported at 2x, the CSS-driven flow has a 560-unit viewBox.
          const unit = w / (clock ? 560 : image.naturalWidth / 2);
          step = 13 * unit;
          x0 = y0 = 6 * unit;
        } else {
          step = parseFloat(getComputedStyle(figure).getPropertyValue("--dot-step"));
          x0 = (w / 2) % step;
          y0 = (h / 2) % step;
        }
      }

      if (!w || !h || !step || reduced.matches) return;
      const phase = ((clock?.currentTime ?? now - start) % period) / period;
      // Leave only the original dot grid while the answer holds and fades.
      const resting = phase >= .47;
      canvas.style.visibility = resting ? "hidden" : "visible";
      if (resting) return;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = colors;
      // Start and finish fully outside the grid, including the curved edges.
      const front = phase * 4.25 - .38;
      for (let y = y0; y < h; y += step) {
        const v = y / h;
        // Keep the crest away from the captions at the edges of the grid.
        const strength = (image ? .36 : .66) * Math.sin(Math.PI * v);
        const crest = front - (v - .5) * .173 - .035 * Math.cos(v * 6);
        for (let x = x0; x < w; x += step) {
          const distance = (x / w - crest) / .315;
          if (Math.abs(distance) >= 1) continue;
          const swell = (1 - distance * distance) ** 2;
          ctx.globalAlpha = strength * swell;
          ctx.beginPath();
          ctx.arc(x, y, (.9 + 2 * swell) * step / 14, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  // Mintlify keeps the shell mounted across navigation. Only animate visible layers.
  function tick(now) {
    for (const canvas of visible) layers.get(canvas)?.(now, false);
    frame = visible.size && !reduced.matches ? requestAnimationFrame(tick) : 0;
  }
  const visibility = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (isIntersecting && layers.has(target)) visible.add(target);
      else visible.delete(target);
    }
    if (!frame && visible.size) tick(performance.now());
  });
  const sizes = new ResizeObserver(entries => {
    for (const {target} of entries) layers.get(target)?.(performance.now(), true);
  });
  reduced.addEventListener("change", () => {
    for (const draw of layers.values()) draw(performance.now(), true);
    if (!frame) tick(performance.now());
  });

  const layout = '[data-layout-item="layout"]';
  const targets = [
    layout,
    ".ai-figure:has(> svg)",
    'figure:has(img[src*="overview.svg"], img[src*="operations.svg"])',
  ].join(",");
  function mount() {
    for (const canvas of layers.keys()) {
      if (canvas.isConnected) continue;
      visibility.unobserve(canvas);
      sizes.unobserve(canvas);
      visible.delete(canvas);
      layers.delete(canvas);
    }
    for (const host of document.querySelectorAll(targets)) {
      if (host.querySelector(":scope > .ai-aurora, :scope > .ai-wipe")) continue;
      const header = host.matches(layout);
      const canvas = document.createElement("canvas");
      canvas.className = header ? "ai-aurora" : "ai-wipe";
      canvas.setAttribute("aria-hidden", "true");
      const draw = header ? aurora(canvas) : dotWipe(canvas, host);
      if (!draw) continue;
      host.prepend(canvas);
      layers.set(canvas, draw);
      visibility.observe(canvas);
      sizes.observe(canvas);
    }
  }
  mount();
  new MutationObserver(records => {
    if (records.some(r => [...r.addedNodes, ...r.removedNodes].some(node =>
      node.nodeType === 1 && (node.matches(targets) || node.querySelector(targets))
    ))) mount();
  }).observe(document.body, {childList: true, subtree: true});
})();
