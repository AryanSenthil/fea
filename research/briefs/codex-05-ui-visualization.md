# Your topic: A fast, beautiful post-processing UI for FEA results that also shows what the AI agent did

Objective: Recommend the rendering and application-shell stack for the desktop UI, the techniques that make result visualization fast on large meshes, and the UI patterns (including AI-specific ones) the app should adopt.

Key questions:
- Rendering stack options: web-based (three.js, Babylon.js, raw WebGPU, VTK.js, deck.gl), Python desktop (PyVista/VTK, trame, vedo), native (Qt with VTK, wgpu in Rust with egui, Bevy, Unity-style engines); application shells (Tauri v2, Electron, native WinUI, Qt). For each: performance with 1-5M element meshes, contour and isoline rendering, deformed-shape animation, cut planes, probes, picking faces and nodes, headless screenshot generation for the agent, Windows packaging, startup time, and how well AI coding agents work with the stack.
- Fast FEA rendering on GPU: per-vertex scalar to colormap lookup in shaders, deformation scaling in shaders, extracting and rendering only the surface mesh, level of detail, instancing; data transfer formats (binary buffers, Apache Arrow, Draco or meshoptimizer compression); keeping the UI at 60 fps while results stream in.
- UI patterns from the best tools: Fusion Simulation, Ansys Discovery and Mechanical, SimScale, nTop, Onshape Simulation, Abaqus/CAE, PrePoMax, ParaView, Femap, Altair SimSolid. What makes result exploration good or bad: legends, switching results, probing, comparing two runs, convergence plots, animation, annotation of maxima. Give concrete, citable examples.
- AI-forward UI: chat panel beside the viewport, an agent action log with provenance ("set 500 N load on face F12"), a run-comparison matrix for sweeps (small multiples), live updates while the agent works, approve and undo for agent actions, reproducibility with the study defined as code or JSON, and how to show confidence and warnings.
- Headless rendering for the agent: offscreen rendering to PNG with camera presets, annotations such as a max-stress marker, consistent color scales across runs for comparison; libraries (VTK offscreen, pyrender, three.js headless via Playwright, wgpu offscreen) and their Windows reliability.
- Look and feel: dark engineering theme, typography, colormaps (perceptually uniform maps such as viridis versus the traditional rainbow for stress, and what the literature says), accessibility, and keeping the UI minimal.

Suggested sources: library documentation and published benchmarks, VTK.js and three.js examples, Tauri v2 documentation, vendor product pages and documentation, UX write-ups and talks on simulation post-processing, colormap research (e.g. Moreland, Crameri).

Output: Save the full report as ./codex-05-ui-visualization.md in your working directory (it is writable), and also return the complete report text as your final message.
