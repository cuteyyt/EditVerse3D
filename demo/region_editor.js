// Project a source-coordinate AABB into the shared viewer. The GLB stays intact.
function createRegionEditor(element, props, trigger, details) {
    const svg = element.querySelector('.region-overlay');
    const canvas = element.querySelector('canvas');
    const tools = element.querySelector('.region-tools');
    const {scene, camera} = details;
    const colors = ['#d44747', '#27884c', '#346bd2'];
    const ns = 'http://www.w3.org/2000/svg';
    let mode = 'resize';
    let drag = null;
    let disposed = false;
    let bounds = props.value.bounds.map(row => [...row]);
    let handles = [];
    let signature = '';

    function node(tag, attributes, parent = svg) {
        const item = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
        parent.appendChild(item);
        return item;
    }

    function project(point) {
        const m = scene.getTransformMatrix().m;
        const [x, y, z] = point;
        const w = x*m[3] + y*m[7] + z*m[11] + m[15];
        if (w <= 0) return null;
        return [(1 + (x*m[0] + y*m[4] + z*m[8] + m[12])/w) * canvas.clientWidth/2,
                (1 - (x*m[1] + y*m[5] + z*m[9] + m[13])/w) * canvas.clientHeight/2];
    }

    function draw() {
        if (disposed || drag) return;
        const nextSignature = JSON.stringify([mode, bounds, Array.from(scene.getTransformMatrix().m),
                                             canvas.clientWidth, canvas.clientHeight]);
        if (signature === nextSignature) return;
        signature = nextSignature;
        svg.replaceChildren();
        handles = [];
        const center = bounds[0].map((v, i) => (v + bounds[1][i])/2);
        const corners = Array.from({length: 8}, (_, i) =>
            [bounds[i & 1][0], bounds[(i >> 1) & 1][1], bounds[(i >> 2) & 1][2]]);
        for (let i = 0; i < 8; i++) for (let axis = 0; axis < 3; axis++) {
            const j = i ^ (1 << axis);
            if (j < i) continue;
            const a = project(corners[i]), b = project(corners[j]);
            if (a && b) node('line', {x1:a[0], y1:a[1], x2:b[0], y2:b[1],
                stroke:'#cf368b', 'stroke-width':2, 'stroke-linecap':'round'});
        }
        const scale = Math.max(...bounds[1].map((v, i) => v - bounds[0][i]), camera.radius*0.15);
        for (let axis = 0; axis < 3; axis++) {
            const origin = project(center);
            const axisPoint = [...center];
            axisPoint[axis] += scale;
            const end = project(axisPoint);
            // An axis seen end-on has no useful screen direction; orbit to reach it.
            if (!origin || !end || Math.hypot(end[0]-origin[0], end[1]-origin[1]) < 12) continue;
            for (const side of mode === 'move' ? [null] : [0, 1]) {
                const point = [...center];
                point[axis] = side === null ? center[axis] + scale*0.65 : bounds[side][axis];
                const p = project(point);
                if (!p) continue;
                if (side === null) node('line', {x1:origin[0], y1:origin[1], x2:p[0], y2:p[1],
                    stroke:colors[axis], 'stroke-width':3});
                const label = side === null ? `Move ${'XYZ'[axis]}` : `${side ? '+' : '−'}${'XYZ'[axis]} face`;
                const g = node('g', {'class':'region-handle', 'data-axis':axis,
                    'data-side':side === null ? 'move' : side, tabindex:0, role:'button', 'aria-label':label});
                node('circle', {cx:p[0], cy:p[1], r:15, fill:'transparent'}, g);
                node('circle', {cx:p[0], cy:p[1], r:6, fill:'white', stroke:colors[axis],
                    'stroke-width':2, 'class':'handle-marker'}, g);
                node('text', {x:p[0]+10, y:p[1]-9, fill:colors[axis], 'font-size':12,
                    'font-weight':600, stroke:'white', 'stroke-width':3, 'paint-order':'stroke',
                    'pointer-events':'none'}, g).textContent = side === null ? 'XYZ'[axis] : `${side ? '+' : '−'}${'XYZ'[axis]}`;
                node('title', {}, g).textContent = label;
                handles.push({g, axis, side, point});
            }
        }
    }

    function commit() {
        props.value = {...props.value, bounds:bounds.map(row => [...row])};
        trigger('input', {phase:'end'});
    }

    function pointerDown(event) {
        if (event.button !== 0) return;
        const handle = handles.find(h => h.g === event.target.closest('.region-handle'));
        if (!handle) return;
        event.preventDefault();
        event.stopPropagation();
        stopCameraMotion();
        const screen = project(handle.point);
        const matrix = Array.from(scene.getTransformMatrix().m);
        drag = {handle, x:event.clientX, y:event.clientY, screen, matrix,
                original:bounds.map(row => [...row]), pointer:event.pointerId};
        // Capture on the SVG, since its children are redrawn during the gesture.
        svg.setPointerCapture(event.pointerId);
        camera.detachControl();
        canvas.style.cursor = 'grabbing';
        trigger('input', {phase:'start'});
    }

    function pointerMove(event) {
        if (!drag || event.pointerId !== drag.pointer) return;
        event.preventDefault();
        const {handle, x, y, screen, matrix:m, original} = drag;
        const nx = 2*(screen[0]+event.clientX-x)/canvas.clientWidth-1;
        const ny = 1-2*(screen[1]+event.clientY-y)/canvas.clientHeight;
        const p = handle.point;
        const qx = p[0]*m[0]+p[1]*m[4]+p[2]*m[8]+m[12];
        const qy = p[0]*m[1]+p[1]*m[5]+p[2]*m[9]+m[13];
        const qw = p[0]*m[3]+p[1]*m[7]+p[2]*m[11]+m[15];
        const axis = 4*handle.axis;
        const ax = m[axis]-nx*m[axis+3], ay = m[axis+1]-ny*m[axis+3];
        // Invert the perspective projection along the selected source axis.
        const distance = (ax*(nx*qw-qx)+ay*(ny*qw-qy))/(ax*ax+ay*ay);
        if (!Number.isFinite(distance)) return;
        bounds = original.map(row => [...row]);
        if (handle.side === null) {
            bounds[0][handle.axis] += distance;
            bounds[1][handle.axis] += distance;
        } else {
            const axis = handle.axis, side = handle.side;
            const minimum = Math.max(camera.radius*1e-5, Number.EPSILON);
            const value = original[side][axis] + distance;
            bounds[side][axis] = side === 0 ? Math.min(value, original[1][axis]-minimum)
                                          : Math.max(value, original[0][axis]+minimum);
        }
        // Keep the input current even before mouse-up, including a Run click immediately after dragging.
        props.value = {...props.value, bounds:bounds.map(row => [...row])};
        const active = drag;
        drag = null;
        draw();
        drag = active;
    }

    function pointerEnd(event) {
        if (!drag || event.pointerId !== drag.pointer) return;
        if (event.type === 'pointercancel') bounds = drag.original;
        drag = null;
        if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
        camera.attachControl(canvas, true);
        canvas.style.cursor = '';
        commit();
        draw();
    }

    function keyDown(event) {
        const handle = handles.find(h => h.g === event.target.closest('.region-handle'));
        if (!handle || !['ArrowLeft','ArrowDown','ArrowRight','ArrowUp'].includes(event.key)) return;
        event.preventDefault();
        const axis = handle.axis;
        const extent = Math.max(...bounds[1].map((v,i) => v-bounds[0][i]));
        const step = extent * (event.shiftKey ? 0.05 : 0.01) *
                     (['ArrowLeft','ArrowDown'].includes(event.key) ? -1 : 1);
        if (handle.side === null) { bounds[0][axis] += step; bounds[1][axis] += step; }
        else {
            const value = bounds[handle.side][axis]+step;
            if (handle.side === 0 ? value >= bounds[1][axis] : value <= bounds[0][axis]) return;
            bounds[handle.side][axis] = value;
        }
        commit();
        draw();
        handles.find(h => h.axis === axis && h.side === handle.side)?.g.focus();
    }

    function changeMode(event) {
        const button = event.target.closest('button[data-mode]');
        if (!button) return;
        mode = button.dataset.mode;
        for (const b of tools.querySelectorAll('button')) b.setAttribute('aria-pressed', b === button);
        draw();
    }

    function stopCameraMotion() {
        Object.assign(camera, {inertialAlphaOffset:0, inertialBetaOffset:0,
            inertialRadiusOffset:0, inertialPanningX:0, inertialPanningY:0});
    }

    function frame() {
        stopCameraMotion();
        const lo = [...bounds[0]], hi = [...bounds[1]];
        for (const mesh of details.model.assetContainer.meshes) {
            if (!mesh.getTotalVertices()) continue;
            const box = mesh.getBoundingInfo().boundingBox;
            for (let axis = 0; axis < 3; axis++) {
                const name = 'xyz'[axis];
                lo[axis] = Math.min(lo[axis], box.minimumWorld[name]);
                hi[axis] = Math.max(hi[axis], box.maximumWorld[name]);
            }
        }
        const center = lo.map((v, i) => (v+hi[i])/2);
        const target = camera.target.clone();
        target.copyFromFloats(...center);
        const {alpha, beta} = camera;
        camera.setTarget(target);
        camera.alpha = alpha;
        camera.beta = beta;
        const radius = Math.hypot(...hi.map((v,i) => (v-lo[i])/2));
        const horizontalFov = 2*Math.atan(Math.tan(camera.fov/2)*canvas.clientWidth/canvas.clientHeight);
        camera.radius = Math.max(camera.lowerRadiusLimit, 1.25*radius/Math.sin(Math.min(camera.fov,horizontalFov)/2));
        details.markSceneMutated();
    }

    tools.hidden = false;
    for (const button of tools.querySelectorAll('button')) {
        button.setAttribute('aria-pressed', button.dataset.mode === mode);
    }
    tools.addEventListener('click', changeMode);
    svg.addEventListener('pointerdown', pointerDown);
    svg.addEventListener('pointermove', pointerMove);
    svg.addEventListener('pointerup', pointerEnd);
    svg.addEventListener('pointercancel', pointerEnd);
    svg.addEventListener('keydown', keyDown);
    const observer = scene.onBeforeRenderObservable.add(draw);
    const resize = new ResizeObserver(() => { if (!drag) { frame(); draw(); } });
    resize.observe(canvas);
    draw();
    return {
        frame,
        refresh() { if (!drag) bounds = props.value.bounds.map(row => [...row]); draw(); },
        dispose() {
            disposed = true;
            if (drag) camera.attachControl(canvas, true);
            scene.onBeforeRenderObservable.remove(observer);
            resize.disconnect();
            tools.removeEventListener('click', changeMode);
            svg.removeEventListener('pointerdown', pointerDown);
            svg.removeEventListener('pointermove', pointerMove);
            svg.removeEventListener('pointerup', pointerEnd);
            svg.removeEventListener('pointercancel', pointerEnd);
            svg.removeEventListener('keydown', keyDown);
            svg.replaceChildren();
            tools.hidden = true;
        },
    };
}
