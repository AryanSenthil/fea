# Review 06: visualization, rendering for Claude, desktop UI technology (stack layer 8)

Reviewer: review swarm, 2026-12-19. Scope: the technology foundation only. The UI's look is undecided and is not judged here.
Labels: (E) estimate, (U) unverified. "Local check" means a read-only test on machine A today (headless Edge, scratch profile; nothing installed).

## 1. TL;DR

1. **Keep Tauri 2.13.1 + React + three.js r187 (WebGL2), but only as the display layer.** On machine A, the same Chromium build as the installed WebView2 runtime (159.0.4402.55) gets hardware WebGL2 (ANGLE D3D11 on the RTX A6000) and a WebGPU adapter (NVIDIA Ampere, 2 GiB max buffer) with no flags (local check). The biggest risk the plan was carrying, "WebView2 GPU behaviour unknown", is mostly retired. Calling `navigator.gpu` inside the Tauri window itself is still a day-1 check.
2. **Add VTK 9.7.2 (via PyVista 0.49.3) as the FE post-processing engine in the Python engine.** It covers quadratic TET10 surfaces, clip and slice, contours, probes, locators and native VTKHDF reading. opus-09 put this work in a "Rust core", which contradicts the owner-confirmed Python engine. Reuse VTK for anything that touches the volume mesh. Write three.js shaders only for colouring, bands, isolines, deformation, clip preview and picking.
3. **Claude's images: keep "same bundle, headless browser" as the primary path, with corrected mechanics.** Use Playwright 1.66.1 with `channel="msedge"` (system Edge, the same build as WebView2, GPU verified) or `channel="chromium"` (new headless). Do not use Playwright's default `chromium-headless-shell`. PyVista `off_screen` becomes a first-class fallback that shares the same view spec, not an emergency-only path.
4. **The rest of the field loses for v1.** vtk.js has no unstructured-grid or tetra classes. trame-vtklocal 1.x needs VTK 10, which is not on PyPI. Qt/PySide6 + VTK is the strongest challenger but gives up UI design freedom. Electron has no remaining advantage. Babylon, Filament, wgpu, Rerun, Polyscope and F3D are not FE post-processors. Add ParaView 6.2.1 as a free "open in ParaView" power-user viewer. Skip Catalyst.
5. **Colormaps: keep viridis (CC0) and batlow (Scientific Colour Maps 9.0.0, MIT, 2026-11-18).** Add the diverging vik and berlin maps from the same set, plus colorcet CET-R4 (a perceptually uniform rainbow, CC-BY-4.0) as the engineer-familiar option ahead of Turbo. Keep one `colormaps.json` LUT file that both renderers read, so the app's view and Claude's renders cannot drift apart.

> **Note, 2026-12-25 (not the reviewer's words).** What the code does today, for items 2 and 3 above, the rows "FE post-processing compute" and "Claude render path"
> in section 2, and section 3.3: pictures are drawn off screen with VTK's own modules (`src/fea/viz/render.py`, `src/fea/viz/faces.py`),
> not with PyVista `off_screen`. PyVista only converts a mesh to a VTK grid and takes its surface (`src/fea/viz/grid.py`). Playwright is
> pinned in the dev group and nothing uses it; there is no app and no viewer bundle yet. The tools are `render_field` and
> `render_views`, not `render_view`.

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| App shell: Tauri | **Keep** (pin 2.13.x; avoid 3.0 alphas) | MIT OR Apache-2.0 | Small Rust shell; WebView2 GPU path verified; `additionalBrowserArgs` and `backgroundThrottling` in WindowConfig [1][2] | Full Rust access to the WebView2 handle (e.g. CapturePreviewAsync [3]) | Native, WebView2 159 on A | 2.13.1, 2026-12-12; 3.0.0-alpha.7 on 2026-12-13 [1] | tauri 2.13.1, @tauri-apps/cli 2.13.1, @tauri-apps/api 2.13.0 |
| UI framework | **Keep** TypeScript + React | MIT | Widest design space for an undecided look; agent-activity views, charts and tables are commodity components (E) | Total | Yes | react 19.3.1, 2026-10-14 [4] | react 19.3.1 |
| 3D display layer | **Keep** three.js WebGLRenderer, narrowed to display only | MIT [4] | ~12M triangles at ~60 fps as one mesh (anecdote, opus-09); A6000 headroom | Own GLSL: LUT texture, bands, isolines, deformation, clip, id picking | WebGL2 on D3D11, verified | r187 (0.187.0), 2026-10-30 [4] | three 0.187.0 |
| FE post-processing compute | **Add VTK via PyVista** (replaces opus-09's Rust core) | VTK BSD-3; PyVista MIT | Native quadratic cells, nonlinear face subdivision, threaded plane cutter, probe, locators, VTKHDF 2.6 [5][6][7] | Full source, Python API, shader replacements | win_amd64 wheels cp310-cp315 [5] | vtk 9.7.2, 2026-11-03; pyvista 0.49.3, 2026-11-24 [5][8] | vtk 9.7.2, pyvista 0.49.3 |
| Claude render path, primary | **Keep, fix mechanics:** Playwright + new-headless Edge/Chromium, same bundle | Apache-2.0 | Pixel parity with the app; hardware GPU verified headless on A (local check) | Same code as the viewport | Yes | playwright 1.66.1, 2026-12-17/18 [8][4] | playwright 1.66.1 (Python), channel msedge |
| Claude render path, fallback | **Keep, promote** PyVista `off_screen` | MIT | No browser and no page load; fewest moving parts | Same view spec (camera, LUT, range) | WGL in the user session (E) | 0.49.3 | as above |
| Colormaps | **Keep + add** | viridis CC0 [9]; SCM 9.0.0 MIT [10]; colorcet CC-BY-4.0 [8]; Turbo Apache-2.0 (opus-09) | Crameri 2020, Moreland 2016 (opus-09) | One shared LUT JSON | n/a | SCM 9.0.0, 2026-11-18; cmcrameri 2.0.2; colorcet 3.2.1 | Bake 256-entry LUTs into the repo |
| Power-user viewer | **Add ParaView** (optional, external) | BSD-3 | Reference VTK GUI; reads VTKHDF natively | pvpython scripting | MSI for Windows, Python 3.12 | 6.2.1 (listing dated 2026-11-10) [11] | 6.2.1 |
| ParaView Catalyst | **Reject** | BSD-3 | Built for in-situ HPC; our results go to VTKHDF anyway | - | - | - | - |
| trame / VTK.wasm | **Reject for v1, watch** | Apache-2.0 | Single VTK renderer for human and Claude | Vue/Vuetify from Python; clashes with React | Yes | trame 4.0.0 (2026-09-09); trame-vtklocal 1.9.0 (2026-12-07), needs VTK 10 [8][12] | - |
| vtk.js | **Reject** | BSD-3 | No UnstructuredGrid or Tetra in Common/DataModel [13] | VTK-style API | Yes | 38.2.20, 2026-12-14 | - |
| PySide6 + pyvistaqt + VTK | **Reject for the product; use as a dev tool** | PySide6 LGPL-3/GPL; Qt Quick 3D GPL-3 or commercial only [14] | Best FE viz per line of code; one renderer | Qt widgets/QML; less design freedom (E) | Yes | PySide6 6.12.1 (2026-12-01); pyvistaqt 0.14.2 (2026-12-16) [8] | dev only |
| Electron | **Reject** (contingency only) | MIT | No edge left: WebView2 GPU verified; headless via Playwright | Same front end | Yes | 45.8.2, 2026-12-18 [4] | - |
| Babylon.js, Filament, wgpu, Rerun, Polyscope, F3D, pygfx | **Reject** (section 3) | Apache/MIT/BSD | No FE post-processing features | - | Polyscope headless is Linux-only [15] | see section 3 | - |

## 3. Per component: challengers and why each won or lost

### 3.1 Shell and UI technology (key question 5)

**Tauri 2 + WebView2 (kept).** The plan's open risk was whether WebView2 exposes a hardware GPU and WebGPU. Local check today: headless Edge 159.0.4402.55, which is the same version as the installed WebView2 runtime, reported this with no flags:
- WebGL2: `ANGLE (NVIDIA, NVIDIA RTX A6000 ... Direct3D11 vs_5_0 ps_5_0, D3D11)`, MAX_TEXTURE_SIZE 16384.
- WebGPU: `navigator.gpu` present; the adapter reports vendor nvidia, architecture ampere, maxBufferSize 2 GiB, maxStorageBufferBindingSize about 2 GiB.

The Edge release notes for 2026 list ongoing WebGPU features (Edge 146-157) [16]. Whether WebView2 inside Tauri exposes exactly the same features is very likely but still (U), because the old Tauri issue reported WebView2 gating it behind a flag [17]. It is a 1-minute check on day 1.

Remaining Tauri risks and their fixes:
- **IPC for large fields.** Do not push field buffers through Tauri IPC. The WebView fetches `float32` buffers straight from the engine's loopback HTTP port with the token. This matches synthesis data-flow arrow 2.
- **Hidden-window throttling.** Tauri 2 has a `backgroundThrottling` window policy [2] (platform behaviour U). Without a window, use the headless path anyway.
- **Evergreen auto-update.** WebView2 can change under the app. For a private tool that is acceptable. If a regression bites, Tauri's `fixedRuntime` pins it (about 180 MB, per fable-03).
- **In-app screenshots.** WebView2's `CapturePreviewAsync` "captures an image of what WebView is displaying" [3]. Canvas readback is simpler and is the plan's path A.

**Qt 6 / PySide6 6.12.1 + VTK (pyvistaqt 0.14.2): strongest challenger, loses.**
- For: every FE post-processing feature comes from VTK with almost no code. Human and Claude would use one renderer (the same VTK pipeline, rendered offscreen). It is all Python, like the engine. LGPL obligations do not matter for a private tool (owner need 5a).
- Against: the owner wants their own UI, "better than open-source FEA front ends", with the look undecided, an agent activity timeline, sweep matrices and rich text. Qt Widgets plus a VTK widget is the look of PrePoMax and FreeCAD. Qt Quick 3D is "Commercial or GPLv3" [14] (fine privately, but it is not the LGPL module).
- AI coding agents are, in my judgement, much more fluent in React than in Qt/QML (E).
- Verdict: web UI. Qt + VTK is the documented pivot if the WebView2 viewport fails the day-1 perf test.

**Electron 45.8.2: loses.** Its two advantages were a pinned Chromium and documented offscreen rendering. Both now come from Playwright plus new-headless Chromium, and the WebView2 GPU path is verified. Keep it only as a contingency: the front end carries over unchanged.

**trame 4.0.0 (Kitware, Apache-2.0): loses for v1.**
- For: the Python engine would serve the viewport directly, either by remote rendering (server-side VTK frames) or by local rendering through VTK.wasm (trame-vtklocal mirrors a server `vtkRenderWindow` in the browser [12][18]). Human and Claude would then share one real VTK renderer.
- Against, three points:
  1. trame-vtklocal 1.x "will only be compatible with VTK 10" [12], and VTK 10 is not on PyPI (latest is 9.7.2 [5]). A stable pairing today means trame-vtklocal below 1.0 with VTK 9.4-9.6, a line that is being retired.
  2. trame's UI is Vue/Vuetify driven from Python state. It fights a React app and adds a second state system.
  3. Kitware's own README says the vtklocal code base "is still at its infancy" [12].
- Revisit when electronics cooling (CFD: streamlines, volume rendering) arrives. That is where VTK.wasm or remote rendering pays off.

### 3.2 3D display layer and FE post-processing (key questions 1, 2, 4)

What best-in-class FE post-processing needs, and who supplies it:

| Need | VTK 9.7 (Python, in the engine) | three.js (our shaders) | vtk.js |
|---|---|---|---|
| Quadratic TET10 | Native quadratic cells; `vtkDataSetSurfaceFilter.NonlinearSubdivisionLevel` subdivides curved faces [6] | Receives the triangles | No tetra/UG classes [13] |
| Contour bands, isolines | LUT with InterpolateScalarsBeforeMapping; geometric bands for export | Per-fragment bands and `fwidth` isolines (opus-09) | LUT, scalar bar |
| Clipping, slices | Exact clip and `vtkPlaneCutter` ("fast because it is threaded", builds a search structure for repeated cuts [7]) | Shader clip while dragging | Polydata only |
| Probes | `vtkProbeFilter`, static cell locator, full-precision values | GPU id-buffer pick, then ask the engine | Picking on polydata |
| Deformed shape, mode animation | `warp_by_vector` for exports | Vertex-shader `x0 + s*u*sin(phase)`, one uniform per frame | Possible |
| Large meshes | Threaded filters on 64 cores (E) | Surface-only buffers; 3M vertices is about 36 MB of positions (opus-09) | Polydata only |
| VTKHDF results (the plan's storage format) | Native reader and writer, format 2.6 [19] | - | - |

**Answer to Q4:** reuse VTK for everything that touches the volume mesh. Writing slicing, quadratic subdivision, probing and locators ourselves would be weeks of work, and VTK already has them tested. Write only the thin three.js display layer, about one FEA material and a picking pass (opus-09's spec). That code is small, fully ours, and the most customizable part for the owner's look. vtk.js adds little: it cannot hold the FE mesh, and its scalar bars and presets are easy to replicate.

**Challengers for the in-app renderer:**
- **Babylon.js 9.40.0** (Apache-2.0, 2026-12-14) [4]. Mature WebGPU, but no FE features and no edge over three.js for a few-draw-call scientific scene. Loses on ecosystem size.
- **Filament 1.82.0** (Apache-2.0, 2026-12-14) [20]. A physically based rendering engine for realistic materials. Its npm build is stale (1.53.4, 2024) [4]. Wrong tool.
- **wgpu 31.0.1 / Rust.** Native and headless-capable, but needs a Rust renderer beside a Python engine, and the cost is high. **WebGPU in the UI:** available (verified headless), but stay on WebGLRenderer for v1. opus-09 cites user reports of higher CPU overhead in WebGPURenderer, and the FE display needs no compute in the browser.
- **pygfx 0.18.0 / wgpu-py 0.33.0** (BSD-2) [8]. A modern Python WebGPU renderer with offscreen rendering. Pre-1.0 and without FE filters. Watch only.
- **Rerun 0.47.0** (MIT/Apache) [21]. A multimodal logging viewer with no FE post-processing. At most a solver-debugging aid.
- **Polyscope 2.6.1** (MIT). A research mesh viewer; headless "on linux machines" only [15]. Loses on Windows.
- **F3D 4.0.1** (BSD-3, 2026-10-31) [22]. A fast minimalist viewer; reads VTKHDF since 3.2 and renders `--output` PNGs (changelog, secondary). It has no bands, probes or legends policy, and PyVista covers the same ground. Not needed.

### 3.3 Headless rendering for Claude on Windows (key question 3)

Ranked by reliability on machine A:

1. **Headless Edge, new mode, driven by Playwright 1.66.1 `channel="msedge"`.** This is the same build as WebView2 (159.0.4402.55 on A). Hardware GPU was verified with no flags. Nothing to download: Playwright uses the installed Edge [23].
   - Caveat: Playwright's *default* headless browser is `chromium-headless-shell`, which "closely follows the old headless mode" [23]. Chromium has removed the automatic SwiftShader fallback for WebGL [24], so that shell may give no WebGL at all. Use `channel="msedge"`, or `channel="chromium"` for a version pinned to Playwright.
   - Keep one warm browser context in a render worker. Expected latency is about 0.2-1 s per image once warm (E).
   - Chrome's GPU-flag recipes (`--use-angle=vulkan` and so on) are Linux recipes [25]; they are not needed on Windows (local check).
2. **PyVista 0.49.3 `off_screen=True` in the viz worker.** No browser, page, or port is involved. VTK on Windows renders through WGL in the user's session (E). It fails if the engine ever runs as a Windows service (session 0), which the plan does not do.
   - This path is fully reproducible because the wheel is pinned. Because it shares the camera, range and LUT spec, its images differ from the app's only in lighting and antialiasing.
3. **In-app canvas readback** when the window is open (path A in the plan).
4. **ParaView pvpython** for one-off scripted renders by Claude. Optional.

**For Claude specifically:** Opus 5.5 is in the high-resolution tier (2,576 px long edge, 4,784 visual tokens). The cost is ceil(w/28) x ceil(h/28) tokens, so 1024x768 costs 1,036 tokens [26].
- Requests with more than 20 images impose a stricter per-image limit; keeping every side under 3,000 px avoids it [26].
- Default to 1024x768. Offer 1920x1080 (2,691 tokens) only on request.
- For sweeps, return one contact sheet image (N thumbnails, shared legend) rather than N images.
- Numbers always come from JSON, never from reading the image (opus-09, fable-04; agreed).

**GPU sharing.** On A, GPU 0 drives the display and both GPUs run under WDDM (opus-13). On the likely machine B there is one A6000 for display, viewport, headless renders and solver. Use render-on-demand everywhere, and run headless renders between solver kernels when a solve is active (E).

### 3.4 Colormaps

- **viridis is CC0** [9]. **Scientific Colour Maps 9.0.0 (batlow, vik, berlin, roma and others) is MIT on Zenodo, dated 2026-11-18** [10]. This resolves opus-09's open licence question.
- **Add CET-R4 ("rainbow4", Kovesi, via colorcet, CC-BY-4.0, needs attribution).** It is a perceptually uniform rainbow: it answers the "engineers expect blue-to-red" objection better than Turbo, which is not uniform.
- Keep Turbo (Apache-2.0) as an opt-in.
- Keep the safety-factor threshold map (opus-09).
- Bake 256-entry LUTs into one repo file consumed by both three.js and VTK. Then a sweep image from either renderer uses identical colours.

## 4. Errata in the earlier work

| File | Claim | Correction | Source |
|---|---|---|---|
| opus-09 2.1, 2.2, 4.3 | Boundary extraction, slicing, isosurfaces and nodal averaging run in a "Rust core" that also hosts the MCP server | Contradicts the owner-confirmed "Python engine with a thin Rust (Tauri) shell". Put this work in a Python viz worker on VTK 9.7.2/PyVista; the MCP server lives in the Python engine | owner-decisions; synthesis C1/C3 |
| opus-09 2.1; synthesis C8 | PyVista 0.48.0 (May 2026); "PyVista 0.48 fallback" | 0.49.3 (2026-11-24) | [8] |
| opus-09 2.1 | VTK 9.6 (2026-02-09) presented as current | 9.7.2 (2026-11-03); 9.7.0 released 2026-08-14 with VTKHDF 2.6 and a graphics/windowing split | [5][19] |
| opus-09 2.1, 3.1; synthesis 9, 16; fable-03 spike 2 | WebGPU in WebView2 unknown, may need `--enable-unsafe-webgpu` | On A, the same build (159.0.4402.55) exposes WebGPU and hardware WebGL2 on the A6000 with no flags; only the in-Tauri check remains | local check; [16][17] |
| opus-09 2.5 | "Headless Chrome disables the GPU by default"; needs GPU flags | True of the Linux recipes. On Windows, new-headless Edge used the A6000 with no flags. Playwright's default `chromium-headless-shell` is old-mode and risks having no WebGL now that SwiftShader fallback is removed. Use `channel="msedge"` or `"chromium"` | local check; [23][24][25] |
| opus-09 2.1 table | vtk.js "built-in cutters ... good for prototyping" as an FE viewport | vtk.js has no UnstructuredGrid or tetra classes; it cannot hold an FE mesh | [13] |
| opus-09 2.1 table | Qt 6 + VTK: "heavy C++ build, LGPL obligations" | PySide6 6.12.1 + pyvistaqt 0.14.2 are pip wheels with no C++ build. LGPL is moot for a private tool (need 5a). Qt Quick 3D is GPL-3 or commercial, not LGPL | [8][14]; owner need 5a |
| opus-09 2.1 | Electron 45.3.3 | 45.8.2 (2026-12-18 UTC); synthesis already fixed this | [4] |
| opus-09 2.6 | Licence of the Crameri colormap data unconfirmed; v9.0 "now exists" | SCM 9.0.0 is MIT, published 2026-11-18. viridis is CC0 | [9][10] |
| opus-09 2.2 point 8 | Pin the viewport to the display GPU, solver on the other A6000 | Holds on A only. Machine B probably has one A6000 that also drives the display: render on demand and schedule headless renders | owner-decisions (machine B) |
| opus-09 2.3 | PrePoMax: "do not copy code (GPL-3)" | Private use relaxes this (need 5a); patterns-only is still wise if the app is ever shared | owner need 5a |
| fable-03 Q&A table | PySide6 version "not checked"; LGPL relinking duties | 6.12.1 (2026-12-01); duties are triggered by distribution only | [8]; need 5a |
| fable-03 spike 2 | Kill: under 30 fps means server-side PyVista PNGs | Better pivot order: (1) decimation, (2) PySide6 + VTK native viewport, (3) image streaming | this review |
| fable-04 | Return renders as `resource_link` "so the agent fetches only what it needs" | Whether Claude Code automatically fetches and shows a `resource_link` image is (U). Return inline image content for "look" calls, or have the CLI write a PNG that Claude reads; test on day 1 | (U) |
| fable-04 | 1568 px / 1568 tokens standard; 2576 / 4784 high-res | Correct; Opus 5.5 is in the high-res tier | [26] |
| synthesis 3.1 C2 | three.js r187 "(MIT, U)" | MIT verified | [4] |
| synthesis 9; 12 risk 10 | Electron as the planned fallback | Contingency only; Qt + VTK is the stronger pivot | section 3.1 |

## 5. What the build needs on day 1 from this layer

**Install (machine A already has Node 26.15.1 and WebView2 159; MSVC is still missing per opus-13):**
- Rust stable-msvc.
- tauri 2.13.1, @tauri-apps/cli 2.13.1, @tauri-apps/api 2.13.0.
- react 19.3.1, three 0.187.0 (pin exact).
- In the engine's uv environment: `vtk==9.7.2`, `pyvista==0.49.3`, `playwright==1.66.1`. No `playwright install` is needed with `channel="msedge"`.
- Dev only: `pyvistaqt==0.14.2` + `PySide6==6.12.1`.
- Optional, installed by the owner: ParaView 6.2.1 MSI.

**Smoke tests (in order, about half a day):**
1. **V1, GPU in the real shell.** A blank Tauri window logs the WebGL2 `UNMASKED_RENDERER` and `navigator.gpu.requestAdapter()`. Pass: the string contains "RTX A6000" and an adapter is returned. My probe page is at `<user folder>\AppData\Local\Temp\claude\s\892516406354\scratchpad\gputest\t.html`; reuse it.
2. **V2, VTK post-processing.** Load a Gmsh TET10 cantilever into PyVista and write VTKHDF. Then:
   - extract the surface (NonlinearSubdivisionLevel 1);
   - slice it with `vtkPlaneCutter`;
   - probe one node;
   - `off_screen` screenshot at 1024x768 with banded viridis from the shared LUT file.

   Pass: under 2 s cold for 500k DOF, and the probe matches the nodal value.
3. **V3, headless parity.** Playwright `channel="msedge"`, headless, loads the viewer bundle from the engine's loopback port and renders the same view. Pass: PNG under 1 s warm; same legend range and camera as V2; visual match.
4. **V4, viewport performance** (synthesis spike 6). 2M-tet TET10 surface: orbit at most 16 ms per frame, field switch at most 100 ms, with fields fetched over loopback HTTP rather than Tauri IPC.
5. **V5, Claude round trip.** An MCP `render_view` returns an inline PNG and JSON. Confirm that Claude Code shows the image, and compare with a `resource_link` return.

## 6. Sources

1. https://crates.io/api/v1/crates/tauri and https://api.github.com/repos/tauri-apps/tauri/releases - tauri 2.13.1 (2026-12-12), 3.0.0-alpha.7 (2026-12-13), MIT OR Apache-2.0.
2. https://v2.tauri.app/reference/config/ - WindowConfig `additionalBrowserArgs` (Windows only; differing args need different data directories), `backgroundThrottling`.
3. https://learn.microsoft.com/en-us/dotnet/api/microsoft.web.webview2.core.corewebview2.capturepreviewasync - "Captures an image of what WebView is displaying."
4. https://registry.npmjs.org (three 0.187.0, 2026-10-30, MIT; @kitware/vtk.js 38.2.20, BSD-3; @kitware/vtk-wasm 3.0.6, 2026-10-13; @babylonjs/core 9.40.0; electron 45.8.2, 2026-12-18; filament 1.53.4, 2024; react 19.3.1; playwright 1.66.1; @tauri-apps/api 2.13.0, @tauri-apps/cli 2.13.1).
5. https://pypi.org/project/vtk/ - 9.7.2 (2026-11-03), release history, win_amd64 wheels cp310-cp315, BSD-3.
6. https://vtk.org/doc/nightly/html/classvtkDataSetSurfaceFilter.html - NonlinearSubdivisionLevel for unstructured grids with nonlinear faces.
7. https://vtk.org/doc/nightly/html/classvtkPlaneCutter.html - threaded plane cutter with a search structure for repeated cuts.
8. https://pypi.org/pypi/{pyvista,pyvistaqt,trame,trame-vtklocal,PySide6,PyQt6,f3d,polyscope,rerun-sdk,pygfx,wgpu,playwright,cmcrameri,colorcet}/json - versions, dates and licences as quoted (queried 2026-12-19).
9. https://raw.githubusercontent.com/BIDS/colormap/master/LICENSE.txt - mpl-colormaps (viridis) under CC0.
10. https://zenodo.org/api/records/1243862/versions/latest - Scientific colour maps 9.0.0, 2026-11-18, MIT licence.
11. https://www.paraview.org/files/v6.2/ - ParaView 6.2.0 and 6.2.1 Windows MSI/ZIP (Python 3.12); see also https://www.kitware.com/paraview-6-1-0-release-notes/.
12. https://pypi.org/project/trame-vtklocal/ - 1.9.0 (2026-12-07), Apache-2.0; ">=1 will only be compatible with VTK 10"; "still at its infancy".
13. https://api.github.com/repos/Kitware/vtk-js/contents/Sources/Common/DataModel - class list (PolyData, ImageData and others; no UnstructuredGrid or Tetra).
14. https://doc.qt.io/qt-6/qtquick3d-index.html - Qt Quick 3D "Commercial or GPLv3" (Qt 6.12).
15. https://polyscope.run/features/headless_rendering/ - headless rendering "on linux machines".
16. https://learn.microsoft.com/en-us/microsoft-edge/web-platform/release-notes/157 (and 146, 148, 150, 152, 153) - WebGPU features in Edge 2026; WebView2 runtime moved to a 2-week cadence from 152.
17. https://github.com/tauri-apps/tauri/issues/6381 - older report of the WebView2 WebGPU flag.
18. https://www.kitware.com/vtk-wasm-and-its-trame-integration/ - VTK.wasm scene serialization, WebGL2, limitations (2024).
19. https://docs.vtk.org/en/latest/release_details/9.7.html - VTK 9.7 released 2026-08-14; VTKHDF 2.6; graphics/windowing split; WebGPU work.
20. https://api.github.com/repos/google/filament/releases - v1.82.0 (2026-12-14).
21. https://crates.io/api/v1/crates/rerun and https://api.github.com/repos/rerun-io/rerun/releases - 0.47.0 (2026-12-16), MIT OR Apache-2.0; wgpu 31.0.1 (2026-12-05).
22. https://api.github.com/repos/f3d-app/f3d/releases - v4.0.1 (2026-10-31); VTKHDF and `--output` from the F3D changelog (secondary).
23. https://playwright.dev/docs/browsers - headless shell vs new headless (`channel: 'chromium'`); branded Edge via `msedge`.
24. https://groups.google.com/a/chromium.org/g/blink-dev/c/yhFguWS_3pM - Intent to Remove: SwiftShader fallback for WebGL (opt-in `--enable-unsafe-swiftshader`).
25. https://developer.chrome.com/blog/supercharge-web-ai-testing - GPU flags for headless Chrome (Linux/Vulkan recipe).
26. https://platform.claude.com/docs/en/build-with-claude/vision - 28 px patches, high-resolution tier (Claude 4.7+, including Opus 5.5) 2,576 px / 4,784 tokens; many-image rule.
27. Local check on machine A, 2026-12-19: Edge and WebView2 runtime 159.0.4402.55 (registry); `msedge --headless=new --dump-dom` probe page, with and without GPU flags, gave identical results: WebGL2 ANGLE D3D11 RTX A6000; WebGPU adapter nvidia/ampere, maxBufferSize 2,147,483,648.
