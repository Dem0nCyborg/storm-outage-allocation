import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { gsap } from "gsap";
import { union, type Geo } from "../lib/geo";
import type { Rect } from "../lib/camera";
import { outBin, type Clock, type StormModel } from "../lib/playback";
import { int, pct } from "../lib/format";
import { reducedMotion, useUI } from "../lib/store";
import { hideTip, moveTip, showTip } from "./Tooltip";
import { openExplain } from "./Explain";

// 3D view of a storm: each county of the storm is raised by its share of customers out (square
// root scale, so 1% is visible next to 40%), coloured with the 2D map's ramp; the other study
// counties lie flat for context. Drag to orbit, right-drag to pan, scroll to zoom. Loaded only
// when the 3D view is opened (three.js is a separate chunk).

// CSS colours (any syntax the browser accepts, e.g. the minifier's `#fff3`) as an opaque
// colour three.js can read: the 2D canvas normalises them to #rrggbb or rgba(r, g, b, a).
const probe = document.createElement("canvas").getContext("2d")!;
const css = (name: string) => {
  probe.fillStyle = "#000";
  probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#000";
  const v = String(probe.fillStyle);
  const m = v.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  return m ? `rgb(${m[1]}, ${m[2]}, ${m[3]})` : v;
};

export default function Map3D({
  model,
  clock,
  geo,
  rect,
  focus,
}: {
  model: StormModel;
  clock: Clock;
  geo: Geo;
  rect: Rect;
  focus: Rect; // where the storm should sit inside the canvas (clear of the header)
}) {
  const host = useRef<HTMLDivElement>(null);
  const theme = useUI((s) => s.theme);
  const api = useRef<{ resize: (w: number, h: number, fx: Rect) => void; recolor: () => void } | null>(null);

  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(rect.w, rect.h);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const f = model.file;
    const box = union(f.counties.fips.map((x) => geo.county.get(x)!.bbox));
    const cx = (box[0][0] + box[1][0]) / 2;
    const cy = (box[0][1] + box[1][1]) / 2;
    const size = Math.max(box[1][0] - box[0][0], box[1][1] - box[0][1], 20);
    const maxH = size * 0.32;
    const heightOf = (share: number) => Math.max(0.15, maxH * Math.sqrt(Math.min(share, 0.4) / 0.4));

    const world = new THREE.Group();
    scene.add(world);

    const shapesFor = (fips: string) =>
      geo.polygons(fips).map((rings) => {
        const toV = (r: [number, number][]) => r.map(([x, y]) => new THREE.Vector2(x - cx, -(y - cy)));
        const s = new THREE.Shape(toV(rings[0]));
        rings.slice(1).forEach((h) => s.holes.push(new THREE.Path(toV(h))));
        return s;
      });

    // context: every other study county, flat
    const inStorm = new Set(f.counties.fips);
    const flatMat = new THREE.MeshBasicMaterial(); // unlit: keeps the exact land colour
    const flatEdges = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.35 });
    for (const c of geo.counties) {
      if (inStorm.has(c.id)) continue;
      const [[x0, y0], [x1, y1]] = c.bbox;
      if (x1 < cx - size * 1.1 || x0 > cx + size * 1.1 || y1 < cy - size * 1.1 || y0 > cy + size * 1.1) continue;
      const g = new THREE.ExtrudeGeometry(shapesFor(c.id), { depth: 0.12, bevelEnabled: false });
      const m = new THREE.Mesh(g, flatMat);
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(g, 40), flatEdges));
      world.add(m);
    }

    // the storm's counties, raised
    const colors = Array.from({ length: 8 }, () => new THREE.Color());
    const noData = new THREE.Color();
    const edgeMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.55 });
    const meshes = f.counties.fips.map((fips, c) => {
      const g = new THREE.ExtrudeGeometry(shapesFor(fips), { depth: 1, bevelEnabled: false });
      const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 });
      const m = new THREE.Mesh(g, mat);
      m.userData.c = c;
      m.scale.z = heightOf(0);
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(g, 40), edgeMat));
      world.add(m);
      return m;
    });

    const hemi = new THREE.HemisphereLight(0xffffff, 0x222228, 1.1);
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-size * 0.8, -size * 1.4, size * 2.2);
    scene.add(hemi, sun);

    const camera = new THREE.PerspectiveCamera(34, rect.w / rect.h, size / 50, size * 40);
    camera.up.set(0, 0, 1);
    // Put the storm at the centre of `focus` (the open map area), and size it to fit there.
    const frame = (w: number, h: number, fx: Rect) => {
      camera.aspect = w / h;
      camera.setViewOffset(w, h, w / 2 - (fx.x - rect.x + fx.w / 2), h / 2 - (fx.y - rect.y + fx.h / 2), w, h);
      camera.updateProjectionMatrix();
    };
    frame(rect.w, rect.h, focus);
    const t = Math.tan(THREE.MathUtils.degToRad(17));
    // the storm's extent spans `size` world units; give it the smaller side of the focus area
    const fitDist = (size * 1.1 * rect.h) / (2 * t * Math.min(focus.h, focus.w));
    scene.fog = new THREE.Fog(0x000000, fitDist * 0.9, fitDist * 2.1);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = THREE.MathUtils.degToRad(72);
    controls.minDistance = size * 0.4;
    controls.maxDistance = size * 6;
    controls.target.set(0, 0, maxH * 0.15);

    // camera on a sphere around the target: polar 0 = straight down
    const view = { polar: 0.001, azim: -0.35, dist: fitDist };
    const place = () => {
      const { polar, azim, dist } = view;
      camera.position.set(
        controls.target.x + dist * Math.sin(polar) * Math.sin(azim),
        controls.target.y - dist * Math.sin(polar) * Math.cos(azim),
        controls.target.z + dist * Math.cos(polar),
      );
      camera.lookAt(controls.target);
    };
    place();
    let intro: gsap.core.Tween | null = null;
    if (reducedMotion()) {
      view.polar = 0.95;
      place();
    } else {
      // the one authored moment of this view: tilt from the 2D map's top-down view into 3D
      intro = gsap.to(view, { polar: 0.95, duration: 1.5, ease: "power3.inOut", onUpdate: place, onComplete: () => void (intro = null) });
    }
    controls.addEventListener("start", () => {
      intro?.kill();
      intro = null;
    });

    const recolor = () => {
      for (let b = 0; b < 8; b++) colors[b].set(css(`--out-${b}`));
      noData.set(css("--map-nodata"));
      flatMat.color.set(css("--map-land"));
      (scene.fog as THREE.Fog).color.set(css("--bg"));
      flatEdges.color.set(css("--line-3"));
      edgeMat.color.set(css("--bg"));
      last.fill(-2);
      clock.seek(clock.t);
    };
    const last = new Int8Array(meshes.length).fill(-2);
    const off = clock.on((t) => {
      const i = Math.min(Math.floor(t), model.slots - 1);
      meshes.forEach((m, c) => {
        const v = model.frac[c][i];
        const share = v < 0 ? 0 : v / 10_000;
        m.scale.z = heightOf(share);
        const b = v < 0 ? -1 : outBin(share);
        if (b !== last[c]) {
          (m.material as THREE.MeshStandardMaterial).color.copy(b < 0 ? noData : colors[b]);
          last[c] = b;
        }
      });
    });
    recolor();

    // hover: the county under the pointer
    const ray = new THREE.Raycaster();
    const ptr = new THREE.Vector2();
    const onMove = (e: PointerEvent) => {
      if (e.buttons) return hideTip();
      const r = renderer.domElement.getBoundingClientRect();
      ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, camera);
      const hit = ray.intersectObjects(meshes, false)[0];
      renderer.domElement.style.cursor = hit ? "pointer" : "";
      if (!hit) return hideTip();
      const c = hit.object.userData.c as number;
      const i = Math.min(Math.floor(clock.t), model.slots - 1);
      const v = model.frac[c][i];
      const cty = geo.county.get(f.counties.fips[c])!;
      showTip(
        {
          title: `${cty.p.name}, ${cty.p.state}`,
          rows: [
            ["Out now", v < 0 ? "no data" : `${pct(v / 1e4)} · ${int((v / 1e4) * f.counties.customers[c])}`],
            ["Actual peak", pct(f.counties.actual_peak[c])],
          ],
        },
        e.clientX,
        e.clientY,
      );
      moveTip(e.clientX, e.clientY);
    };
    // click (not a drag) on a raised county: explain it
    let down: { x: number; y: number } | null = null;
    const onDown = (e: PointerEvent) => void (down = { x: e.clientX, y: e.clientY });
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
      const r = renderer.domElement.getBoundingClientRect();
      ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, camera);
      const hit = ray.intersectObjects(meshes, false)[0];
      if (!hit) return;
      hideTip();
      openExplain({ kind: "county", fips: f.counties.fips[hit.object.userData.c as number] }, null);
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerleave", hideTip);

    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });

    api.current = {
      resize: (w, h, fx) => {
        renderer.setSize(w, h);
        frame(w, h, fx);
      },
      recolor,
    };

    return () => {
      intro?.kill();
      off();
      hideTip();
      renderer.setAnimationLoop(null);
      controls.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
          o.geometry.dispose();
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          mats.forEach((mm) => mm.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
      api.current = null;
    };
    // the scene is built once per storm; size and theme are applied below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, clock, geo]);

  useEffect(() => {
    api.current?.resize(rect.w, rect.h, focus);
  }, [rect.w, rect.h, focus]);
  useEffect(() => {
    api.current?.recolor();
  }, [theme]);

  return (
    <div
      ref={host}
      className="map3d"
      style={{ left: rect.x, top: rect.y, width: rect.w, height: rect.h }}
      aria-label="3D view of the storm's counties, height is the share of customers out"
      role="img"
    />
  );
}
