# Fast, beautiful FEA post-processing UI that also shows what the AI agent did

Agent: opus-09 (Claude Opus 5.5), topic codex-05-ui-visualization. Date: 2026-12-18.
Method: web search plus fetching primary pages (release pages, vendor help, papers). Items marked "unverified" were seen only in search snippets or secondary sources. The earlier Codex log for this topic was used only for leads; I re-checked everything I state here.

## 1. Executive summary

1. **App shell: Tauri v2 (Rust core plus a TypeScript UI in WebView2). Confidence: medium-high.** Tauri 2.13.1 (Dec 12, 2026), MIT/Apache-2.0. The Rust backend hosts the MCP server, job orchestrator and result store, and sends raw binary buffers to the UI without JSON. Fallback: Electron 45.x (own Chromium, documented GPU offscreen rendering) if WebView2 GPU behaviour or headless capture is unreliable in the first prototype.
2. **Viewport: three.js (r187, Oct 30, 2026) with a small custom FEA shader layer. Confidence: medium.** v1 uses WebGLRenderer plus GLSL ShaderMaterial (lowest risk, best known to AI coding agents); keep shaders small so they can move to WebGPURenderer/TSL, which falls back to WebGL 2 automatically. vtk.js (v38.2.20, Dec 14, 2026) is an algorithm reference, not the viewport.
3. **Heavy geometry work happens outside the browser. Confidence: high.** Surface extraction, slicing, isosurfaces, nodal averaging and max/min search run in the Rust core (64 cores) or on the solver GPU. The GPU then only does 1D-texture colormap lookup, banding/isolines in the fragment shader and deformation `x + s*u` in the vertex shader; mode-shape animation is one uniform update per frame.
4. **Agent images come from the same renderer the human sees. Confidence: medium.** A `render_view` MCP tool returns PNG plus JSON (camera, legend range, colormap, max value and location): rendered in-app when the UI is open, otherwise from the same web bundle headless (Electron OSR or Playwright-driven Chromium with GPU flags). PyVista `off_screen=True` is only the emergency fallback.
5. **Every agent action is an event on a versioned JSON study document, shown in an activity timeline. Confidence: high (design opinion).** Entries carry a readable summary, the raw MCP call, a diff and a viewport highlight; undo reverts an event; costly actions pass an approval gate. SimScale's 2026 agent (chat over results, MCP access, agent screenshots, deterministic code execution, PDF reports) documents no approvals or action log, which leaves room to stand out.
6. **The sweep hero view is a small-multiples matrix plus a metric-versus-parameter chart. Confidence: high.** Locked shared legend, synced camera, pass/fail chips. Fusion's Compare already syncs camera, result type and legend min/max; make sharing the default.
7. **Results defaults: banded contours, max/min markers always on, out-of-range colours, explicit singularity warning. Confidence: high.** Ansys: contour bands default, 4-14 bands, up to 20 local min/max probes. SimScale: custom below/above-range colours and "scale range to visible parts". Onshape: legend auto-scales away from singular peaks, and users cannot find the minimum safety factor.
8. **Colormaps. Confidence: medium-high.** Perceptually uniform, colour-vision-deficiency-safe sequential maps for magnitudes (viridis or Crameri batlow family), diverging maps centred on zero for signed fields, "Turbo (classic rainbow)" opt-in. Crameri 2020, Moreland 2016 and Borkin 2011 agree that rainbow/jet distorts data.
9. **Theme: dark neutral, minimal chrome, monospace tabular numbers, viewport-first, chat plus activity on the right. Confidence: medium (opinion).** Ansys Discovery 2026 R1 reworked its themes specifically for results visibility.

## 2. Findings by key question

### 2.1 Rendering stack and application shell

**Verified facts (versions, licenses, status):**

- **three.js:** r187 (30 Oct), r186 (24 Sep), r185 (1 Jul), r184 (16 Apr); year 2026, inferred from r183 dated Feb 18, 2026 in secondary coverage [1][5]. Recent work is almost all WebGPURenderer (parallel pipeline compilation, depth-only targets, compute, WGSL diagnostics) [1]. WebGPURenderer "falls backs to a WebGL 2 backend" when WebGPU is absent; `forceWebGL` exists [2]. A forum user reported r183 WebGPURenderer about 2x slower on CPU and 5-10x slower to first frame than WebGLRenderer on many-mesh scenes (user report [3]; FEA scenes have few draw calls). License MIT (not re-fetched).
- **vtk.js:** v38.2.20 (Dec 14, 2026), v38.2.19 (Dec 11), v38.2.18 (Dec 10); very active [6]. WebGPU backend described as preliminary [7]; WebGL2 is mature. Has HardwareSelector picking, cutters, scalar bars. BSD-3 (not re-fetched).
- **VTK / PyVista / trame:** VTK 9.6 released 2026-02-09 with WebGPU-backend work [8]; PyVista v0.48.0 (May 2, 2026) fixes VTK 9.6.1 issues [9] and supports `Plotter(off_screen=True)` plus `screenshot()` [10]; trame 4.0.0 (Sep 9, 2026), Apache-2.0, desktop via pywebview or Tauri [11].
- **Tauri:** 2.13.1 (Dec 12, 2026), 2.13.0 (Nov 28) [12]. Commands can return `tauri::ipc::Response` wrapping raw bytes, received in JS as an ArrayBuffer [14]. A discussion notes the IPC still rides on fetch and very large payloads can be slow [16]; a third-party plugin self-reports 64 KB in about 2.27 ms via default invoke vs about 0.2 ms via its binary path [15] (unverified).
- **WebGPU in WebView2:** Chrome and Edge 113 shipped WebGPU by default on Windows (D3D12) [17]. A Tauri-1-era issue says WebView2 then needed a flag; a commenter used `additionalBrowserArgs: --enable-unsafe-webgpu` [13]. **I found no authoritative 2026 statement on whether the WebView2 Evergreen runtime exposes `navigator.gpu` by default; test on day 1.** One reason to start on WebGL2.
- **Electron:** v45.3.3 stable on Nov 14, 2026 per the releases index (snippet; current patch unverified) [18]. Documented offscreen rendering (OSR): GPU-accelerated mode (WebGL works), a shared-texture variant (fastest, no CPU copy), CPU bitmap mode capped at 240 fps; frames arrive on `paint` as a NativeImage with `toPNG()` [19].
- **Footprint:** one benchmark (macOS, six-window app) measured 8.6 MiB vs 244 MiB installed and 172 MB vs 409 MB memory for Tauri vs Electron, with similar startup [20]. Irrelevant on a 128 GB workstation.
- **wgpu:** v31.0.0 (Dec 4) and v31.0.1 (Dec 5), year inferred as 2026 [21]. Rerun's viewer (egui + wgpu, native and web with WebGPU/WebGL fallback, MIT/Apache-2.0) is the best public example of this style [22].
- **Commercial reference:** CEETRON Envision for Web (Tech Soft 3D) says its in-browser model handles "FEA surface models of any size as long as the part count is <10k", with an optimized renderer for more than 300k parts and a "Visualization Streamer" pushing server-side CAE data [43]. This supports heavy work in the core, surfaces in the browser.

**Comparison of stack options** (performance columns are inferences unless cited):

| Option | License | Status (Dec 2026) | 1-5M element results (surface render) | Contours / isolines / cut / probe / pick | Headless PNG for agent | Windows packaging and startup | AI-agent fluency | Verdict |
|---|---|---|---|---|---|---|---|---|
| Tauri v2 + TS + three.js | MIT/Apache; three.js MIT | Tauri 2.13.1, three r187 | Good if surface-only and few draw calls; a forum anecdote shows about 12M triangles at about 60 fps as one mesh [4] | All custom shaders (easy); cuts and isosurfaces computed in Rust | Needs a capture path (in-app readback, or headless Chromium) | Small MSI/NSIS, uses system WebView2 | Very high (TS/React and three.js are heavily represented) | **Recommended** |
| Electron + TS + three.js | MIT (bundles Chromium with third-party licences) | 45.x | Same as above, but with a pinned Chromium | Same | **Best documented**: OSR with GPU [19] | Large (around 100-250 MB), but irrelevant here | Very high | **Fallback** |
| vtk.js in either shell | BSD-3 | v38.2.20 | Fine on the WebGL2 backend; WebGPU preliminary [7] | Built-in cutters, scalar bars, HardwareSelector | Same as the web options | Same | Medium (VTK idioms) | Good for prototyping; borrow algorithms |
| PyVista / VTK / trame (Python) | MIT / BSD-3 / Apache-2.0 | PyVista 0.48, VTK 9.6, trame 4.0 | VTK handles large unstructured grids natively | Everything built in (slice, clip, contour, probe) | **Mature** `off_screen` [10] | Python plus VTK wheels to freeze; slower startup | High for Python | Use as a lab and debug tool, not the product |
| Rust egui + wgpu (Rerun-style) | MIT/Apache | wgpu 31, egui active | Excellent; direct GPU access, shared GPU with CUDA possible | All custom | **Native offscreen**, no browser | Single exe, fast startup | Medium (fewer examples; UI polish is harder) | Credible "all-Rust" alternative |
| Qt 6 + VTK (C++) | Qt LGPLv3/GPL/commercial; VTK BSD | mature | Excellent | Built in | Mature | Heavy C++ build, LGPL obligations | Medium-low | Not for a one-person v1 |
| Babylon.js, deck.gl, Bevy, Unity | various | active | deck.gl is geospatial-first; Unity and Bevy are game-engine overkill | Custom | Varies | Varies | Medium | Not recommended |

**Inferences and opinions:**

- The deciding factors are (a) how fast one developer with AI agents can build a beautiful, rich UI (chat, timeline, charts, tables, matrix), where web tech wins clearly, and (b) a robust way for the agent to get images. Tauri wins (a) and ties Electron for in-app capture. Electron wins headless capture on paper. Prototype both capture paths in week 1 (see section 4).
- A hybrid where Tauri composites a native wgpu viewport under the webview is possible, but it adds window-composition complexity on Windows. Not for v1.
- Keep the MCP server in the Rust core, independent of the UI process. The UI is just another client of the core, subscribing to an event stream. The agent then works whether or not the window is open, and the human sees exactly what the agent changed.

### 2.2 Fast FEA rendering on the GPU

**Verified techniques and limits:**

- **Interpolate scalars, then map colours per fragment.** VTK's `InterpolateScalarsBeforeMapping` encodes the lookup table as a 1D texture. Scalars are interpolated across the triangle and looked up per fragment, which avoids colour interpolation that reveals the triangulation and smears contours [25].
  - PyVista enables this by default, arguing that colour interpolation is a poor default for scientific visualization [26].
  - Do the same: upload the colormap as a 256-1024 texel 1D texture (or 2D strip) and sample it with `t = (f - lo) / (hi - lo)`.
- **Banding and isolines in the shader** (standard GPU technique; inference):
  - Bands: quantize t, `t_b = (floor(t*N) + 0.5)/N`.
  - Anti-aliased isolines: `fract(t*N)` combined with `fwidth()` gives lines of constant screen width.
  - This gives Ansys-style "Contour Bands / Smooth / Isolines" modes [33] for free, with no geometry rebuild.
- **Deformation in the vertex shader:** `p = x0 + scale * u`, where u is a per-vertex displacement attribute (or a storage buffer indexed by node id). Changing the deformation scale, or animating a mode shape (`scale * sin(phase)`), is then a uniform update with zero CPU work.
- **Data sizes and limits:**
  - WebGPU's default `maxBufferSize` is 256 MiB and `maxStorageBufferBindingSize` is 128 MiB; higher limits must be requested at device creation [23].
  - Chrome notes that adapters may support much larger buffers (for example 4 GiB) when requested [24].
  - Example arithmetic (inference): 3M surface vertices need 36 MB of float32 positions, 12 MB per scalar field and 36 MB per displacement field. That fits comfortably even within the defaults.
- **Compression and transfer:**
  - meshoptimizer is MIT; its JS/WASM decoders run at 1-3 GB/s with SIMD, and its codec is the basis of glTF `EXT_meshopt_compression` [27].
  - For a local app, compression is unnecessary for the main path: raw typed arrays over Tauri raw-bytes IPC [14] or a custom URI protocol are simpler and faster.
  - Avoid lossy mesh codecs (such as Draco quantization) for result data. You need exact node-id correspondence and exact values for probing (inference; Draco's reordering behaviour was not verified this session).

**Recommended render pipeline** (inference and opinion, grounded in the facts above):

1. **Core (Rust):** extract boundary faces (faces referenced by exactly one element), split quadratic faces into 4 linear triangles, and keep a `surfaceVertex -> nodeId` map. Compute nodal-averaged fields (element-constant "unaveraged" display needs duplicated vertices) plus min/max and their node ids per field.
2. **Transfer:** geometry once per mesh, then one float32 array per field per run (float16 is fine for display; full-precision originals stay in the core for probes). The UI receives ArrayBuffers in a Web Worker and uploads them with `bufferSubData`/`writeBuffer`.
3. **Shaders:** one FEA material with uniforms for colormap texture, `lo`/`hi`, band count, isolines, deformation scale and phase, clip planes, below/above-range colours, and a highlight mask for agent-referenced entities.
4. **Cut planes:** while dragging, clip in the fragment shader (instant). When the drag pauses for about 150 ms, ask the core for an exact slice polygon with interpolated field values (a few-ms parallel job on 64 cores; inference) and render the cap. This "progressive exactness" keeps 60 fps.
5. **Picking and probes:** GPU id-buffer picking (render triangle ids to an integer target, read back 1 pixel; nearest node from barycentrics). Probe values come from the core's full-precision arrays, not the display buffer.
6. **Level of detail:** on RTX A6000s, surfaces of a few million triangles do not need LOD for v1 (a forum anecdote reports about 12M triangles at about 60 fps as a single mesh [4]). Add meshoptimizer simplification only if orbit frame times exceed 16 ms.
7. **Streaming without jank:** render on demand (only when camera or state changes), parse and upload in workers with transferable ArrayBuffers, double-buffer field arrays, and throttle agent-event UI updates to about 10 Hz. Render-on-demand also reduces contention with solver kernels on the same GPUs.
8. **GPU assignment:** Chrome cannot use multiple GPU adapters at once [29]. Pin the viewport to the display GPU and run the solver on the other A6000 by default (inference; confirm with the solver agent).

### 2.3 UI patterns from the best tools (concrete, citable)

| Tool | Pattern worth copying | Source |
|---|---|---|
| Autodesk Fusion Simulation | Compare tab: Synchronize Camera, Result Type and Min/Max (online viewer: "Legends", which also syncs Result Settings); Layouts; Animate; Mesh Display toggle for mesh-independence checks. Result-type sync fails across different study types. A Fusion tip says up to four studies can be compared. | [31][32] |
| Ansys Mechanical | Contour modes: Smooth, Contour Bands (default), Isolines, Solid Fill. Legend bands adjustable from 4 to 14; "Max, Min on Color Bar" toggle. Number of local min/max probe labels defaults to 6 (range 1-20). Probes stay visible when the dynamic legend filters ranges. | [33][34][35] |
| Ansys Discovery 2026 R1 | Reworked "enhanced" dark and light themes, explicitly to improve model and results visibility, standardize colour use and contrast. Live-physics GPU workflow (no specific new results-UI features found). | [36] |
| SimScale (Autumn 2026, Sep 29) | Custom out-of-range colours (for example grey below the lower bound, purple above yield). "Scale range to visible parts" and "scale to selected items", including cut planes, so one hot spot elsewhere does not set the legend. | [37] |
| SimScale (Winter 2026, Dec 11) | Legend number format (auto/decimal/scientific, chosen decimals); live plots during transient runs; undo/redo for visibility changes; faster vector rendering with density control. | [38] |
| Onshape Simulation | Results update automatically when the CAD changes; a progress bar shows early iterations while the solve refines. A results table lists min/max displacement, stress and FOS per simulation. The legend auto-scales away from the absolute max because of singularities; staff suggest pinning the legend at yield. Users could not find a toggle to highlight the minimum FOS. | [40] |
| Altair (now Siemens Simcenter) SimSolid 2026 | Contact-status visualization (open/closed, slip/stick) with user tolerances; draggable legend; bookmarks that record modelling and result views; reaction-force button on the toolbar. | [41] |
| PrePoMax (open source, GPL-3; v2.5.0 Feb 27, 2026) | Option to hide min/max legend values (v2.4.1). Do not copy code from it (GPL-3); patterns only. | [42] |
| ParaView | Changed its default colormap away from rainbow, and later adopted a newer default designed by Samsel, Scott and Moreland. Defaults matter because users keep them. | [47][48] |

**Good vs bad (opinion):** Good result exploration has a legend that tells the truth (shared ranges when comparing, out-of-range colours, visible max/min markers, units, averaging and deformation scale in the caption), one-click result switching that keeps the camera, full-precision probes, synced multi-view comparison, cheap animation and saved views. Bad exploration has per-view auto-scaled legends (two runs look equally red), unflagged singular peaks, a hidden minimum safety factor, an unstated deformation scale, and rainbow false boundaries.

**Concrete spec for v1 results UI** (opinion):

- **Legend panel:** colormap, bands (default 10), lo/hi (auto, "lock across runs", or manual), out-of-range colours, number format, units, and an "averaged nodal / unaveraged element" badge.
- **Markers:**
  - Max and min markers always on, with leader labels. Optional N local maxima (Ansys default 6).
  - A "singularity suspected" badge when the max sits on a re-entrant corner or point constraint, or when the peak is not mesh-converged.
- **Probe tool:** hover shows a live value; click pins a probe annotation (value, node id, coordinates); pinned probes persist across run switches, so the same location can be read across a sweep.
- **Timeline scrubber:** for load steps, transient time and mode number. Mode-shape animation uses a `sin(phase)` uniform.
- **Compare:** a 2x2 or N-up layout with sync toggles for camera, legend and result type, all on by default. A difference plot (run B minus run A on the same mesh) where the mesh matches.

### 2.4 AI-forward UI

**Verified context:**

- SimScale's Engineering AI agent (Autumn 2026) [37]:
  - opens result files directly and answers numeric questions in chat ("maximum temperature on a face");
  - produces a screenshot matching a reference image;
  - orchestrates mesh-independence studies;
  - runs multiple named conversations per project;
  - is reachable via API and MCP, and from inside Onshape [37][39].
- In Winter 2026 it gained [38]:
  - org-level instructions and custom agents/skills;
  - setup editing;
  - PDF reports;
  - for math-heavy tasks, writing and running its own code so that results come from deterministic methods.
- Neither SimScale release page describes an action log, approval steps or undo for agent actions [37][38].
- MCP Apps (SEP-1865, proposed Nov 21, 2025; official extension Jan 26, 2026, spec version 2026-01-26):
  - lets an MCP server declare `ui://` resources rendered in sandboxed iframes inside the host chat, talking back over MCP JSON-RPC [44].
  - Support inside Claude Code specifically was not verified. The owner's main surface will be the app's own window, but an MCP App "result card" could later show a mini viewer inside Claude Desktop chats.
- Microsoft's Guidelines for Human-AI Interaction (Amershi et al., CHI 2019): 18 guidelines in four phases (initially, during interaction, when wrong, over time), validated with 49 practitioners against 20 products. They include "encourage granular feedback" (G15) and "convey the consequences of user actions" (G16) [45].

**Recommended AI-forward design** (opinion; this is the app's differentiator):

1. **Layout:** viewport centre; study tree and runs list on the left; Chat and Activity as two tabs on the right; a bottom drawer for sweep matrix, charts and logs. Chat can collapse to an input bar; the viewport never drops below about 60% of the width.
2. **Study-as-code:** the study (geometry ref, materials, loads, BCs, mesh and solver settings, outputs, sweep definition) is a versioned JSON document whose schema is published to the agent via MCP. Every mutation, by human or agent, is an event `{actor, tool, args, diff, timestamp, cost estimate, status}`. This gives reproducibility, undo (revert the event), branch/compare and an exportable record.
3. **Activity timeline (provenance):** entries read like "Agent set 500 N load on face F12 (was 400 N)" with tool name, arguments, diff and duration. Hovering highlights F12 in the viewport (highlight-mask uniform); clicking opens the diff. Numbers the agent cites in chat (for example "max vM 212 MPa") are links that fly the camera to the node and show the probe. The agent always obtains numbers through query tools, never by reading images, so every quoted value is traceable.
4. **Approvals and undo:** policy-based gates (auto-run under X GPU-minutes or Y runs, ask above that, always ask before deleting results). The approval card states consequences: number of runs, estimated time, which GPU, what will be overwritten (Amershi G16). Undo per event, plus a "revert to before this conversation" checkpoint.
5. **Sweep matrix (small multiples):** one thumbnail per run, all with the same camera and a locked shared legend (the Fusion sync idea, made the default [31]). Under each: max stress, max deflection, first mode and minimum safety factor as pass/warn/fail chips against user targets. Beside the grid: a metric-vs-parameter chart with the threshold line and the chosen design point. Clicking a cell opens the run; runs fill in live as they finish, with progress rings.
6. **Confidence and warnings** as chips on each run, repeated in the agent's chat summary: mesh convergence (metric changed by less than 2-5% on refinement?), singularity suspected, small-strain assumption exceeded, unit sanity, solver residuals and warnings, contact status anomalies. The Onshape legend auto-scaling around singularities shows these are real, common pitfalls [40].
7. **Live updates:** the core broadcasts events (queued, meshing, solving N%, results ready). The UI shows an "agent is working" status line and a pulsing activity entry without stealing camera focus; the agent's `render_view` calls never move the human's camera unless asked.

### 2.5 Headless rendering for the agent

**Verified facts:**

- Headless Chrome disables the GPU by default. Chrome's team documents flag sets (for example `--enable-unsafe-webgpu`; the Vulkan/ANGLE flags shown are for Linux) and recommends checking chrome://gpu for "WebGPU: Hardware accelerated" [28][29].
- Chrome cannot use multiple GPU adapters simultaneously; there is a high-performance-GPU preference [29].
- A Playwright issue reports GPU rendering problems that could only be avoided by disabling the GPU. That report is WSL-specific [30].
- Electron OSR provides GPU-accelerated offscreen frames as NativeImage, which can be saved via `toPNG()` [19].
- PyVista and VTK: `Plotter(off_screen=True)` plus `screenshot()` is the documented path [10]. Historic VTK reports show offscreen colour differences from texture resampling when interpolating scalars, so test colour fidelity [25].
- wgpu supports native rendering to textures with buffer readback; Rerun demonstrates a production wgpu renderer [21][22]. I found no Windows-specific reliability data for headless wgpu in 2026.

**Recommendation** (opinion):

1. **The `render_view` MCP tool** takes `run_id`, field, component, camera preset (iso, front, top, right, "fit max", or a saved bookmark), size, legend mode (`shared_sweep`, `locked`, `auto`), annotations (max, min, probes, cut plane), deformation scale and background (dark/light).
   - It returns a PNG plus JSON: camera matrix, legend lo/hi and colormap, max/min values with node ids and coordinates, and warnings.
   - The JSON makes the image self-describing and reproducible.
2. **Path A (the UI is open):** render inside the app to an offscreen framebuffer at the requested size, read it back and encode it in a worker. This uses the same shaders as the human view, so screenshots match exactly.
3. **Path B (no UI):**
   - With Tauri, launch the same frontend bundle in headless Chromium via Playwright with GPU flags, served by the core. Verify on the owner's machine that `chrome://gpu` reports hardware acceleration for WebGL2 on D3D11.
   - With Electron, use OSR directly.
   - Either way, the renderer code stays single-source.
4. **Path C (fallback):** a PyVista off-screen script for debugging and for cases where the web path fails. It produces a different look, so do not use it for sweep matrices.
5. **Consistent colour scales across runs:** compute the shared range over all runs in a sweep, or lock it at yield and colour exceedance with the "above" colour. Store the range in the study document so that later renders reproduce it exactly.
6. **Camera presets** are defined relative to the part's bounding box and principal axes, so they are stable across thickness sweeps whose geometry changes slightly.

### 2.6 Look and feel

**Verified colormap research:**

- Crameri, Shephard and Heron, "The misuse of colour in science communication", Nature Communications 11:5444 (2020) [46]:
  - Colour maps with uneven gradients, or that are unreadable with colour-vision deficiency, "remain prevalent", including rainbow and red-green maps.
  - In rainbow maps, yellow is the brightest colour and draws the eye even though it is not at an end or the centre of the scale.
  - They recommend scientifically derived maps.
  - The Scientific Colour Maps are archived on Zenodo (v8.0.1 cited; v9.0 now exists with refined vik and berlin centres) [53].
  - The cmcrameri Python package is MIT. The licence of the colormap data itself was not confirmed (unverified) [53].
- Moreland, "Why We Use Bad Color Maps and What You Can Do About It" (HVEI 2016): rainbow persists because of simplicity, aesthetics and inertia. ParaView changed its default away from rainbow [47]. A later IEEE CG&A paper (Samsel, Scott, Moreland) introduced a newer ParaView default [48].
- Moreland's "Cool to Warm" diverging map was ParaView's earlier default. It is noted to lose uniqueness in greyscale [54].
- Liu and Heer, "Somewhere Over the Rainbow" (CHI 2018): an empirical comparison of quantitative colormaps, single-hue versus multi-hue [49].
  - A secondary summary says participants were slower and more error-prone with jet [50]; not checked against the original.
  - A later study (Reda and Szafir, "Rainbows Revisited") reportedly found rainbow most accurate for one specific task (seen only in a search summary; unverified). The literature is not unanimous for every task.
- Borkin et al., IEEE TVCG 2011 (artery visualization) [51]:
  - A perceptually appropriate map led to fewer diagnostic mistakes than a rainbow map, and task completion with rainbow in 3D was nearly twice as slow.
  - The often-quoted 39% to 91% accuracy jump compares the whole 2D HemoVis tool against the 3D rainbow view, not colormap alone.
- Google's Turbo (Aug 20, 2019) is an "improved rainbow" that reduces jet's false detail, banding and colour-blindness ambiguity, but is still not perceptually uniform. Its data is Apache-2.0 [52].

**Recommendations** (opinion, informed by the above):

- **Colormaps:** magnitudes (von Mises, displacement magnitude, temperature) get a perceptually uniform sequential map (viridis or a Crameri batlow-family map). Signed fields (principal stresses, displacement components, temperature change) get a diverging map centred on zero (Crameri vik or Moreland cool-warm). Safety factor gets a threshold map (distinct colour below 1.0, a caution band up to a user target such as 1.5, then neutral greys), so the eye goes to failure, not to "high numbers". "Turbo (classic)" is opt-in, with bands on by default to reduce false gradients.
- **Theme:** dark neutral grey (not pure black) with one accent colour reserved for selection and agent highlights, never reused in colormaps; a light theme for reports and exports; thin separators, no gradients on chrome.
- **Typography:** a clean sans for UI (for example Inter or IBM Plex Sans) and a monospace with tabular numerals for all values (JetBrains Mono or IBM Plex Mono), so numbers align in tables and legends (opinion; font licences not re-verified).
- **Accessibility:** colour-vision-deficiency-safe maps by default; never encode pass/fail by red vs green alone; text contrast at WCAG 2.2 AA (4.5:1; not re-fetched); full keyboard access. Every UI action is also an MCP tool, so no capability is UI-only.
- **Minimalism:** the viewport dominates; result controls live in one compact legend panel with advanced options behind "More"; the agent does the rest by request.

## 3. Risks, unknowns and what to prototype first

**Risks and unknowns:**

1. **WebGPU in WebView2 (unverified for 2026).** Mitigation: start on WebGL2 (three.js WebGLRenderer, or WebGPURenderer with forceWebGL). Nothing in v1 needs WebGPU compute in the UI.
2. **Headless capture under Tauri.** Hidden WebView2 windows may throttle or suspend rendering (unverified). Mitigation: in-app capture when the window exists; headless Chromium or Electron OSR otherwise.
3. **IPC throughput for large fields.** Tauri IPC rides on fetch [16]. For 50-100 MB transfers, measure; if slow, use a local custom protocol or a localhost HTTP endpoint from the Rust core, streaming chunked binary.
4. **GPU contention.** Solver kernels and the viewport share the GPUs. Mitigation: render on demand, and use a dedicated solver GPU.
5. **Colormap acceptance.** Engineers expect blue-to-red. Mitigation: keep Turbo as a one-click option, banded by default, and show both maps in the onboarding sample.
6. **Unaveraged and element results** need duplicated vertices per element face (about 3x vertex count). Budget memory, and offer the "averaged vs unaveraged" toggle only where meaningful.
7. **Hardware note outside my scope:** the earlier log claimed NVIDIA's GA102 whitepaper gives FP64 as 1/64 of FP32, not 1/32 as in the shared brief. I did not verify this; flagging it for the solver agents.

**Prototype first (2-3 weeks):**

1. **Day 1-3:** Tauri v2 + Vite + React + three.js. Load a 2M-tet quadratic mesh surface (from any public CalculiX or gmsh example) with von Mises plus displacement. Implement the 1D-texture colormap, bands, isolines and deformation scale. Measure orbit frame time and field-switch latency on the A6000; target under 16 ms per frame and under 100 ms per field switch.
2. **Day 3-5:** IPC benchmark: 20/60/200 MB field transfers via Tauri raw-bytes Response versus a custom protocol versus a localhost HTTP stream.
3. **Day 5-8:** `render_view` MCP tool. Path A (in-app) and Path B (Playwright plus headless Chromium with GPU). Compare pixel output. Also try Electron OSR with the same bundle to decide the shell.
4. **Week 2:** cut-plane progressive slicing in Rust; GPU id picking plus probe; max/min markers.
5. **Week 2-3:** activity timeline on a JSON event log; sweep matrix with a shared legend fed by fake runs; approval gate on a "run sweep" tool.

## 4. Decisions for the owner

1. **Shell: Tauri v2 (recommended) vs Electron.** Tauri gives a Rust core (MCP server, orchestration and geometry processing in one language with the solver side), a small footprint and MIT/Apache licensing. Electron gives a pinned Chromium and documented GPU offscreen rendering. Recommendation: Tauri, with a 1-week spike that includes the headless-capture test. If capture or WebView2 GPU behaviour is flaky, switch to Electron early; the front-end code carries over unchanged.
2. **Viewport engine: three.js with a custom FEA shader layer (recommended) vs vtk.js vs an all-Rust wgpu renderer.**
   - three.js maximizes UI velocity and AI-agent fluency.
   - vtk.js gives more built-in algorithms but VTK-style APIs.
   - wgpu gives one native renderer that also runs headless and could compile to WASM (Rerun-style), at a higher build cost.
   - Recommendation: three.js now, with geometry algorithms in Rust so that a later renderer swap is cheap.
3. **Where post-processing compute lives: the Rust core and solver GPU (recommended) vs in-browser compute shaders.** The core keeps full-precision data, serves both UI and MCP identically, and avoids browser memory limits. The browser only colours and draws.
4. **Default colormap policy: perceptually uniform by default, Turbo opt-in (recommended) vs rainbow by default.** The literature supports the former. Showing the choice early avoids user complaints later.

## 5. Sources

1. https://github.com/mrdoob/three.js/releases - r184-r187 dates and WebGPURenderer changes (fetched).
2. https://threejs.org/docs/pages/WebGPURenderer.html.md - WebGPURenderer falls back to WebGL 2; forceWebGL option (fetched).
3. https://discourse.threejs.org/t/webgpurenderer-2x-slower-cpu-and-5-10x-slower-first-frame-than-webglrenderer-on-many-mesh-scenes-r183-same-on-both-backends/91904 - user report of WebGPURenderer CPU overhead (snippet; anecdotal).
4. https://discourse.threejs.org/t/significant-performance-drop-and-high-cpu-usage-with-batchedmesh/67324 - about 12M triangles at about 60 fps as a single Mesh versus about 20 fps with BatchedMesh (snippet; anecdotal, GPU unspecified).
5. https://app.cinevva.com/news/2026-03-18-threejs-r183-render-pipeline - r183 dated Feb 18, 2026 (secondary).
6. https://github.com/Kitware/vtk-js/releases - vtk.js v38.2.18-v38.2.20, Dec 2026 (fetched).
7. https://kitware.github.io/vtk-js/docs/develop_webgpu.html - vtk.js WebGPU support described as preliminary (snippet).
8. https://docs.vtk.org/en/latest/release_details/9.6.html - VTK 9.6 released 2026-02-09, WebGPU backend work (snippet).
9. https://zenodo.org/records/19987819 - PyVista v0.48.0, May 2, 2026, VTK 9.6.1 fixes (snippet).
10. https://docs.pyvista.org/api/plotting/_autosummary/pyvista.Plotter.screenshot.html - off_screen plus screenshot API (snippet).
11. https://pypi.org/project/trame and https://kitware.github.io/trame/guide/deployment/desktop.html - trame 4.0.0, Apache-2.0, pywebview/Tauri desktop (snippets).
12. https://v2.tauri.app/release/tauri/ - Tauri 2.13.1 (Dec 12, 2026) and recent versions (fetched).
13. https://github.com/tauri-apps/tauri/issues/6381 - WebGPU in WebView2 via additionalBrowserArgs (snippet; Tauri 1 era).
14. https://docs.rs/tauri/2.10.0/src/tauri/ipc/mod.rs.html - IPC response with a raw-bytes variant (snippet).
15. https://github.com/userFRM/tauri-conduit - self-reported binary IPC benchmark (snippet; unverified).
16. https://github.com/orgs/tauri-apps/discussions/11915 - Tauri v2 IPC uses fetch; large payloads reported slow (snippet).
17. https://web.dev/blog/webgpu-supported-major-browsers - WebGPU in Chrome/Edge 113 on Windows (D3D12) (snippet).
18. https://releases.electronjs.org/ - Electron 45.3.3 stable, Nov 14, 2026 (snippet; current patch unverified).
19. https://www.electronjs.org/docs/latest/tutorial/offscreen-rendering - Electron OSR modes, shared texture, 240 fps cap, paint/toPNG (fetched).
20. https://dev.to/gethopp/tauri-vs-electron-performance-bundle-size-and-the-real-trade-offs-1el4 - Tauri vs Electron size/memory benchmark, macOS (snippet).
21. https://github.com/gfx-rs/wgpu/releases - wgpu v31.0.0/v31.0.1, December (fetched).
22. https://docs.rs/crate/re_viewer/0.33.0/source/src/lib.rs - Rerun viewer on egui plus wgpu, MIT/Apache, WebGPU with WebGL fallback (snippet).
23. https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits - WebGPU default buffer limits (snippet).
24. https://developer.chrome.com/blog/new-in-webgpu-133 - requesting higher adapter limits (snippet).
25. https://kitware.com/what-is-interpolatescalarsbeforemapping-in-vtk - 1D texture colour lookup per fragment; avoids triangulation artifacts (snippet).
26. https://docs.pyvista.org/examples/02-plot/interpolate-before-map - PyVista enables interpolate-before-map by default (snippet).
27. https://github.com/zeux/meshoptimizer and https://cdn.jsdelivr.net/npm/meshoptimizer@1.3.0/README.md - MIT; JS decoders at 1-3 GB/s; EXT_meshopt_compression (snippets).
28. https://developer.chrome.com/blog/supercharge-web-ai-testing - headless Chrome disables the GPU by default; flags to enable it (snippet).
29. https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips - chrome://gpu checks; no simultaneous multi-adapter use (snippet).
30. https://github.com/microsoft/playwright/issues/21813 - Playwright GPU rendering issue, WSL context (snippet).
31. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-COMPARE-RESULTS-CONCEPT.htm - Fusion Compare sync options, layouts, animate, mesh display (fetched).
32. https://www.autodesk.com/products/fusion-360/blog/quick-tip-compare-simulation-results/ - up to four studies compared (snippet).
33. https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_sim/AWEResultsLegend.html - Ansys legend: bands 4-14, max/min on colour bar, contour modes (snippet).
34. https://ansyshelp.ansys.com/public/views/secured/corp/v251/en/wb_sim/ds_graphics_ctrlpanel.html - local min/max probe count default 6, range 1-20 (snippet).
35. https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/wb_sim/ds_dynamic_legend.html - dynamic legend does not hide probes (snippet).
36. https://www.ansys.com/blog/whats-new-ansys-discovery-2026-r1 - enhanced dark/light themes for results visibility (snippet).
37. https://www.simscale.com/blog/whats-new-simscale-autumn-2026/ - Engineering AI agent results queries, screenshots, MCP; out-of-range colours; scale-to-visible (fetched).
38. https://www.simscale.com/blog/whats-new-simscale-winter-2026/ - legend number format, live plots, visibility undo, agent code execution, PDF reports (fetched).
39. https://www.engineering.com/simscale-launches-engineering-ai-agent-within-onshape/ - SimScale agent inside Onshape (snippet).
40. https://cad.onshape.com/help/Content/simulation.htm, https://forum.onshape.com/discussion/21052/in-simulation-what-is-the-number-at-the-end-of-the-bar and https://forum.onshape.com/discussion/23964/how-to-find-determine-simulation-min-max-values - real-time results, legend auto-scaling vs singularities, min/max visibility complaints (snippets).
41. https://help.altair.com/ss/en_us/topics/simsolid/release_notes/rn_2026_simsolid_r.htm and https://altair.com/blog/articles/Post-processing-results---become-a-Altair-SimSolid-expert - SimSolid 2026 contact visualization, draggable legend, bookmarks; Siemens rebrand (snippets).
42. https://prepomax.fs.um.si/downloads/ and https://prepomax.discourse.group/t/a-new-developer-preview-prepomax-version-v2-4-1-has-been-released/3087 - PrePoMax versions, GPL-3, hide min/max legend values (snippets).
43. https://docs.techsoft3d.com/ceetron/1.3/envision-web/architecture.html and https://docs.techsoft3d.com/ceetron/latest/main/release-notes/1-7-0.html - Envision for Web architecture, part-count limits, streamer (snippets).
44. https://modelcontextprotocol.io/seps/1865-mcp-apps-interactive-user-interfaces-for-mcp and https://blog.modelcontextprotocol.io/posts/2026-01-26-mcp-apps/ - MCP Apps ui:// resources, sandboxed iframes, Jan 26, 2026 (snippets).
45. https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/ - 18 human-AI interaction guidelines, CHI 2019 (snippet).
46. https://www.nature.com/articles/s41467-020-19160-7 - Crameri et al. 2020, misuse of colour (snippet).
47. https://www.osti.gov/servlets/purl/1338147 - Moreland 2016, why we use bad colour maps; ParaView default change (snippet).
48. https://www.osti.gov/biblio/2438911 - Samsel, Scott, Moreland, new ParaView default colormap (snippet).
49. https://idl.uw.edu/papers/quantitative-color - Liu and Heer, CHI 2018 colormap study (snippet).
50. https://sci.utah.edu/~vdl/papers/2019_eurovis_implicit-discretization.pdf - secondary summary of Liu and Heer's jet findings (snippet; unverified against original).
51. https://iis.seas.harvard.edu/papers/borkin11-infoviz.pdf and https://www.seas.harvard.edu/news/2011/10/diagnose-heart-disease-visualization-experts-recommend-simpler-approach - Borkin et al. 2011 rainbow vs perceptual map; 39% to 91% (whole tool) (snippets).
52. https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/ - Turbo colormap, Apache-2.0 data (snippet).
53. https://zenodo.org/record/1243862 and https://pypi.org/project/cmcrameri - Crameri Scientific Colour Maps v8/v9; cmcrameri MIT (snippets).
54. https://discourse.paraview.org/t/use-scientifically-derived-colour-scheme-as-default/9721 - Cool to Warm history and greyscale limitation (snippet).

Unverified or not re-fetched this session: three.js MIT licence; vtk.js BSD-3 licence; the WebView2 2026 WebGPU default; Electron's exact current patch version; the "Rainbows Revisited" result; Draco reordering behaviour; the Inter/JetBrains Mono licences; the GA102 FP64 ratio.
