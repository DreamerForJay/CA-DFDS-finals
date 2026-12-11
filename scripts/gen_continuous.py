# -*- coding: utf-8 -*-
"""Continuous CARLA sequences for the demo (DEMO_ASSETS C-J1 / C-L1 / C-B1 ②③, DEMO_PLAN §7 S1–S5).

Capture setup = scripts/gen_multivehicle.py / get_dataset2.py (Town10HD, first usable spawn point, sun behind the camera
at 45°, 2048×1536, 40 mm lens, focus 1500 cm, f/1.4 (R) + f/22 (L), shutter 60, ISO 100, histogram exposure,
blur_amount 1.0, camera 4.0 m ahead of the ego at z = 0.8 m, target = vehicle.firetruck.actors, GT = camera → rear bumper).
Differences from the discrete dataset (written to meta.json):
  * the target slides continuously (kinematic set_transform every tick, 30 fps sim time) instead of 12 static positions;
  * motion_blur_intensity = 0 on the measuring cameras, so the only blur is defocus (the dataset's target was static);
  * an instance-segmentation camera gives the exact target mask per frame (vehicle instance in the central third);
  * two extra observer cameras (not used for measuring): side view (third person) and top-down view, 1920×1080 JPG.

Scenarios (distance d(t) of the target's rear bumper from the camera, metres):
  S1 approach      red     6.7 → 1.2, 10 s           (= vehicle approaching the rear camera while reversing)
  S2 roundtrip     green   1.2 → 6.7 → 1.2, 16 s
  S3 colors        red, green, blue, yellow (none of them in the calibration set), 6.7 → 1.2, 3 s each
  S4 parking       blue    6.7 → 1.5, 8 s, two parked cars beside the path (mask must keep only the target)
  S5 agv           red     camera z = 0.35 m, 3.0 → 1.2 → 3.0, 10 s (only 1–3 m; calibration was at z = 0.8 m)

Output: <DATA>/continuous/<scenario>/{R,L,mask,side,top}/f<nnnn>.{png,png,png,jpg,jpg} + frames.csv + meta.json
Usage (CARLA server on port 2000): ../venv-carla/Scripts/python.exe scripts/gen_continuous.py S1 [S2 ...]
"""
import os, sys, json, time, math, queue, csv, shutil
import numpy as np
import cv2
import carla

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
OUT = os.path.join(DATA, 'continuous')
APERTURES = [1.4, 22.0]
FOCAL_MM, SENSOR_MM, FOCUS_CM = 40.0, 36.0, 1500.0
W, H = 2048, 1536
OW, OH = 1920, 1080
CAM_X = 4.0
FPS = 30
FOV = math.degrees(2 * math.atan(SENSOR_MM / (2 * FOCAL_MM)))
COLORS = {'red': '255,0,0', 'green': '0,255,0', 'blue': '0,0,255', 'yellow': '255,255,0'}


def ease(a, b, n):
    s = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    return a + (b - a) * s


def plan(name):
    """list of segments: (color, distances array). A new segment = target re-spawned (colour change)."""
    if name == 'S1':
        return dict(title='approach', cam_z=0.8, side_cars=False, segs=[('red', ease(6.7, 1.2, 10 * FPS))])
    if name == 'S2':
        return dict(title='roundtrip', cam_z=0.8, side_cars=False,
                    segs=[('green', np.concatenate([ease(1.2, 6.7, 8 * FPS), ease(6.7, 1.2, 8 * FPS)]))])
    if name == 'S3':
        return dict(title='colors', cam_z=0.8, side_cars=False, segs=[(c, ease(6.7, 1.2, 3 * FPS)) for c in COLORS])
    if name == 'S4':
        return dict(title='parking', cam_z=0.8, side_cars=True, segs=[('blue', ease(6.7, 1.5, 8 * FPS))])
    if name == 'S5':
        return dict(title='agv', cam_z=0.35, side_cars=False,
                    segs=[('red', np.concatenate([ease(3.0, 1.2, 5 * FPS), ease(1.2, 3.0, 5 * FPS)]))])
    raise SystemExit(f'unknown scenario {name}')


def rgb_cam(bl, fstop, w=W, h=H, fov=FOV, measure=True):
    b = bl.find('sensor.camera.rgb')
    attrs = [('image_size_x', w), ('image_size_y', h), ('sensor_tick', 0.0), ('fov', fov)]
    if measure:
        attrs += [('focal_distance', FOCUS_CM), ('fstop', fstop), ('shutter_speed', 60.0), ('iso', 100.0),
                  ('exposure_mode', 'histogram'), ('blur_amount', 1.0), ('motion_blur_intensity', 0.0)]
    else:
        attrs += [('motion_blur_intensity', 0.0)]
    for k, v in attrs:
        if b.has_attribute(k):
            b.set_attribute(k, str(v))
    return b


def seg_cam(bl):
    b = bl.find('sensor.camera.instance_segmentation')
    for k, v in (('image_size_x', W), ('image_size_y', H), ('sensor_tick', 0.0), ('fov', FOV)):
        b.set_attribute(k, str(v))
    return b


def bgr(img, h, w):
    return np.frombuffer(img.raw_data, np.uint8).reshape(h, w, 4)[..., :3]


def target_mask(img):
    """Exact target mask from the instance-segmentation camera. CARLA 0.10 instance ids are not the actor ids, so the
    target = the vehicle instance with the most pixels in the central third of the image (the lane straight ahead);
    parked cars beside the path (S4) fall outside that band."""
    a = np.frombuffer(img.raw_data, np.uint8).reshape(H, W, 4)        # BGRA; R = semantic tag, G/B = instance id
    inst = a[..., 1].astype(np.int32) + 256 * a[..., 0].astype(np.int32)
    veh = np.isin(a[..., 2], [14, 15, 16, 17, 18, 19])
    band = np.zeros_like(veh); band[:, W // 3: 2 * W // 3] = True
    sel = veh & band
    if not sel.any():
        return np.zeros((H, W), np.uint8)
    ids, cnt = np.unique(inst[sel], return_counts=True)
    return (veh & (inst == ids[np.argmax(cnt)])).astype(np.uint8)


def run(name, client):
    P = plan(name)
    root = os.path.join(OUT, f'{name}_{P["title"]}')
    if os.path.exists(root):
        shutil.rmtree(root)
    for sub in ('R', 'L', 'mask', 'side', 'top'):
        os.makedirs(os.path.join(root, sub))
    world = client.get_world(); bl = world.get_blueprint_library()
    st = world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = 1.0 / FPS; world.apply_settings(st)
    actors, npc = [], None
    meta = dict(scenario=name, title=P['title'], map=world.get_map().name, fps=FPS, fov_deg=FOV, focus_cm=FOCUS_CM,
                apertures=APERTURES, cam_x=CAM_X, cam_z=P['cam_z'], target='vehicle.firetruck.actors', colors={},
                motion_blur_intensity=0.0, side_cars=[], created=time.strftime('%Y-%m-%d %H:%M'),
                note='kinematic target (set_transform each tick); GT = camera to rear bumper along the lane direction')
    rows = []
    try:
        ego_bp = bl.find('vehicle.firetruck.actors')
        for sp in world.get_map().get_spawn_points():
            sp.location.z += 0.5
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego:
                break
        actors.append(ego)
        world.set_weather(carla.WeatherParameters(cloudiness=0.0, precipitation=0.0, sun_azimuth_angle=sp.rotation.yaw + 180.0,
                                                  sun_altitude_angle=45.0, rayleigh_scattering_scale=0.05, fog_density=0.0))
        tf = carla.Transform(carla.Location(x=CAM_X, z=P['cam_z']), carla.Rotation(yaw=0))
        qs = {}
        for f, sub in zip(APERTURES, ('R', 'L')):
            c = world.spawn_actor(rgb_cam(bl, f), tf, attach_to=ego); q = queue.Queue(); c.listen(q.put); qs[sub] = q; actors.append(c)
        s = world.spawn_actor(seg_cam(bl), tf, attach_to=ego); q = queue.Queue(); s.listen(q.put); qs['mask'] = q; actors.append(s)
        ego.set_simulate_physics(True)
        for _ in range(20):
            world.tick()
        ego.set_simulate_physics(False)
        et = ego.get_transform(); fwd = et.get_forward_vector(); right = et.get_right_vector()
        cam_loc = et.location + CAM_X * fwd
        # observer cameras (world-fixed): side view 9 m to the right of the path midpoint, top-down above it
        mid = cam_loc + 1.0 * fwd                 # between the ego's rear and the farthest target position
        side_loc = mid + 16.0 * right; side_loc.z = et.location.z + 3.0
        side = world.spawn_actor(rgb_cam(bl, 22.0, OW, OH, 55.0, measure=False),
                                 carla.Transform(side_loc, carla.Rotation(pitch=-7.0, yaw=et.rotation.yaw - 90.0)))
        q = queue.Queue(); side.listen(q.put); qs['side'] = q; actors.append(side)
        top_loc = cam_loc + 1.5 * fwd; top_loc.z = et.location.z + 24.0
        top = world.spawn_actor(rgb_cam(bl, 22.0, OW, OH, 60.0, measure=False),
                                carla.Transform(top_loc, carla.Rotation(pitch=-90.0, yaw=et.rotation.yaw)))
        q = queue.Queue(); top.listen(q.put); qs['top'] = q; actors.append(top)
        if P['side_cars']:
            for bp_id, lat, d in (('vehicle.lincoln.mkz', -3.0, 8.0), ('vehicle.dodge.charger', 3.0, 6.0)):
                b = bl.find(bp_id)
                if b.has_attribute('color'):
                    b.set_attribute('color', '180,180,180')
                loc = cam_loc + d * fwd + lat * right; loc.z = et.location.z + 0.6
                v = world.try_spawn_actor(b, carla.Transform(loc, et.rotation))
                if v:
                    actors.append(v); meta['side_cars'].append(dict(blueprint=bp_id, lateral_m=lat, ahead_m=d))
        for _ in range(10):
            world.tick()
        k = 0
        for si, (color, dists) in enumerate(P['segs']):
            if npc:
                npc.destroy(); npc = None
            b = bl.find('vehicle.firetruck.actors'); b.set_attribute('role_name', 'target')
            if b.has_attribute('color'):
                b.set_attribute('color', COLORS[color])
            meta['colors'][color] = COLORS[color]
            loc = cam_loc + (dists[0] + 8.0) * fwd; loc.z = et.location.z + 1.5
            npc = world.try_spawn_actor(b, carla.Transform(loc, et.rotation))
            if npc is None:
                raise RuntimeError('cannot spawn target')
            npc.set_simulate_physics(True)
            for _ in range(30):
                world.tick()
            gz = npc.get_location().z; npc.set_simulate_physics(False); half = npc.bounding_box.extent.x
            meta['half_length_m'] = round(half, 3)
            v3 = lambda v: [round(v.x, 4), round(v.y, 4), round(v.z, 4)]
            meta['geometry'] = dict(cam_loc=v3(cam_loc), fwd=v3(fwd), right=v3(right), ground_z=round(gz, 4),
                                    top_loc=v3(top_loc), top_fov=60.0, side_loc=v3(side_loc), side_fov=55.0, side_pitch=-7.0,
                                    side_yaw=round(et.rotation.yaw - 90.0, 3), observer_size=[OW, OH])

            def place(d):
                tl = cam_loc + (d + half) * fwd; tl.z = gz
                npc.set_transform(carla.Transform(tl, et.rotation))
            place(dists[0])
            for _ in range(15):                    # let auto exposure settle, flush queues
                world.tick()
                for qq in qs.values():
                    while not qq.empty():
                        qq.get()
            for d in dists:
                place(float(d))
                world.tick()
                imgs = {s: qq.get(timeout=20.0) for s, qq in qs.items()}
                tl = npc.get_location(); gt = (tl - cam_loc).dot(fwd) - half
                for s_ in ('R', 'L'):
                    cv2.imwrite(os.path.join(root, s_, f'f{k:04d}.png'), bgr(imgs[s_], H, W), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                m = target_mask(imgs['mask'])
                cv2.imwrite(os.path.join(root, 'mask', f'f{k:04d}.png'), m * 255)
                for s_ in ('side', 'top'):
                    cv2.imwrite(os.path.join(root, s_, f'f{k:04d}.jpg'), bgr(imgs[s_], OH, OW), [cv2.IMWRITE_JPEG_QUALITY, 90])
                rows.append(dict(frame=k, time_s=round(k / FPS, 4), segment=si, color=color, gt_m=round(gt, 4),
                                 plan_m=round(float(d), 4), mask_px=int(m.sum())))
                if k % 60 == 0:
                    print(f'{name} f{k:04d} {color} gt={gt:.3f} m mask={int(m.sum())}', flush=True)
                k += 1
    finally:
        if npc:
            npc.destroy()
        for x in reversed(actors):
            if x is not None and x.is_alive:
                x.destroy()
        st = world.get_settings(); st.synchronous_mode = False; world.apply_settings(st)
    with open(os.path.join(root, 'frames.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta['frames'] = len(rows)
    json.dump(meta, open(os.path.join(root, 'meta.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f'{name} done: {len(rows)} frames -> {root}', flush=True)


def main():
    client = carla.Client('localhost', 2000); client.set_timeout(120.0)
    for name in sys.argv[1:] or ['S1', 'S2', 'S3', 'S4', 'S5']:
        run(name, client)


if __name__ == '__main__':
    main()
