// One decorative header across Mintlify page transitions.
(() => {
  if (document.querySelector(".ai-aurora")) return;

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const canvas = document.createElement("canvas");
  canvas.className = "ai-aurora";
  canvas.setAttribute("aria-hidden", "true");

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

  let draw = aurora(canvas);
  if (!draw) return; // Keep the CSS gradient if WebGL is unavailable.

  let visible = false;
  let frame;
  function update() {
    cancelAnimationFrame(frame);
    if (!visible || !draw) return;
    draw(performance.now(), true);
    if (!reduced.matches) frame = requestAnimationFrame(tick);
  }
  function tick(now) {
    draw(now, false);
    frame = requestAnimationFrame(tick);
  }

  new ResizeObserver(update).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(canvas);
  reduced.addEventListener("change", update);

  function mount() {
    if (draw && !canvas.isConnected) {
      document.querySelector('[data-layout-item="layout"]')?.prepend(canvas);
    }
  }

  // Browsers can drop a WebGL context at any time. Show the CSS gradient until it returns.
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    draw = null;
    cancelAnimationFrame(frame);
    canvas.remove();
  });
  canvas.addEventListener("webglcontextrestored", () => {
    draw = aurora(canvas);
    mount();
  });

  mount();
  new MutationObserver(mount).observe(document.body, { childList: true, subtree: true });
})();
