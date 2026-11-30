"""Observed-map registration and verified teleportation using BGI static assets."""
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from mygi.files import write_image
from mygi.world.landmarks import Teleport, distance


@dataclass(frozen=True)
class MapRegistration:
    screen_to_map: np.ndarray
    inliers: int
    reprojection_error: float
    coverage: float

    def project(self, x: float, z: float) -> tuple[float, float]:
        world = np.float32([[[(16384-z)/4, (12288-x)/4]]])
        point = cv2.perspectiveTransform(world, np.linalg.inv(self.screen_to_map))[0, 0]
        return float(point[0]), float(point[1])


class BigMapMatcher:
    def __init__(self, assets: Path):
        self.xy = np.fromfile(assets/'Teyvat_0_256_SIFT.kp.bin', '<f4').reshape(-1, 7)[:, :2].copy()
        self.descriptors = cv2.imdecode(np.fromfile(assets/'Teyvat_0_256_SIFT.mat.png', np.uint8), 0).astype(np.float32)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=80))
        self.matcher.add([self.descriptors])
        self.matcher.train()
        self.sift = cv2.SIFT_create()

    def measure(self, frame: np.ndarray) -> MapRegistration:
        normalized = cv2.resize(frame, (1920, 1080))
        # Exclude rewards, right-side panels and fixed map controls.
        left, top, right, bottom = 360, 110, 1460, 950
        crop = normalized[top:bottom, left:right]
        query = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25)
        keypoints, descriptors = self.sift.detectAndCompute(query, None)
        if descriptors is None:
            raise ValueError('No big-map features')
        pairs = self.matcher.knnMatch(descriptors, k=2)
        matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
        if len(matches) < 12:
            raise ValueError(f'Big-map distinct matches insufficient: {len(matches)}')
        screen = np.float32([[keypoints[m.queryIdx].pt[0]*4+left,
                              keypoints[m.queryIdx].pt[1]*4+top] for m in matches])
        target = np.float32([self.xy[m.trainIdx] for m in matches])
        matrix, mask = cv2.findHomography(screen, target, cv2.RANSAC, 1.2)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            raise ValueError('Big-map registration failed')
        selected = mask.ravel().astype(bool)
        inliers, ratio = int(selected.sum()), float(selected.mean())
        error = float(np.median(np.linalg.norm(cv2.perspectiveTransform(screen[None], matrix)[0][selected]-target[selected], axis=1)))
        coverage = float(cv2.contourArea(cv2.convexHull(screen[selected]))/((right-left)*(bottom-top)))
        center = np.float32([[[800, 500], [1000, 500], [800, 700]]])
        p = cv2.perspectiveTransform(center, matrix)[0]
        horizontal, vertical = p[1]-p[0], p[2]-p[0]
        sx, sy = float(horizontal[0]/200), float(vertical[1]/200)
        if not (inliers >= 12 and ratio >= .4 and error <= .8 and coverage >= .08 and
                .005 < sx < 4 and .005 < sy < 4 and .92 < sx/sy < 1.08 and
                abs(horizontal[1]) < abs(horizontal[0])*.06 and abs(vertical[0]) < abs(vertical[1])*.06):
            raise ValueError(f'Big-map geometry rejected: n={inliers}, ratio={ratio:.2f}, error={error:.2f}, coverage={coverage:.2f}')
        return MapRegistration(matrix, inliers, error, coverage)


def landmark_center(image: np.ndarray, x: float, y: float):
    """Require the bright icon rim around a cyan core, rather than blue terrain."""
    ix, iy = round(x), round(y)
    left, top = max(0, ix-40), max(0, iy-40)
    patch = image[top:iy+41, left:ix+41]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (80, 80, 130), (120, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 185), (179, 80, 255)) > 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(cyan)
    yy, xx = np.indices(white.shape)
    candidates = []
    for stat, center in zip(stats[1:], centers[1:]):
        if not (4 <= stat[4] <= 700 and stat[2] <= 35 and stat[3] <= 40):
            continue
        cx, cy = center
        offset = distance((left+cx, top+cy), (x, y))
        if offset > 18:
            continue
        radius = np.hypot(xx-cx, yy-cy)
        rim = white & (radius >= 6) & (radius <= 28)
        quadrants = [rim & a & b for a in (xx < cx, xx >= cx)
                     for b in (yy < cy, yy >= cy)]
        if sum(np.count_nonzero(q) >= 3 for q in quadrants) >= 3:
            candidates.append((offset, (float(left+cx), float(top+cy))))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def choose_drag_origin(image: np.ndarray, dx: float, dy: float) -> tuple[int, int]:
    """Choose empty map terrain, keeping the whole gesture inside the canvas.

    Landmark hit areas can consume a held mouse without starting a map drag.
    Use current pixels, not a fixed screen coordinate that may lie on an icon.
    All coordinates here use the map matcher's normalized 1920x1080 space.
    """
    normalized = cv2.resize(image, (1920, 1080))
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (75, 60, 100), (125, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 175), (179, 85, 255))
    # Water and snow can share the icon colors. Only compact components are
    # map symbols; masking whole terrain regions can leave no drag origin.
    colors = cv2.bitwise_or(cyan, white)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(colors)
    compact = np.zeros(count, np.uint8)
    for index, (_, _, width, height, area) in enumerate(stats[1:], 1):
        if width <= 60 and height <= 75 and area <= 2000:
            compact[index] = 255
    clearance = cv2.distanceTransform(255-compact[labels], cv2.DIST_L2, 5)
    choices = []
    for y in range(180, 881, 20):
        for x in range(560, 1361, 20):
            if (560 <= x+dx <= 1360 and 180 <= y+dy <= 880 and clearance[y, x] >= 45):
                choices.append(((x-900)**2+(y-520)**2, x, y))
    if not choices:
        raise ValueError('No clear map terrain for requested drag')
    _, x, y = min(choices)
    return x, y


class MapTravel:
    def __init__(self, game, keyboard, mouse, vision, position, ocr, assets, run_dir, guard, event, *, capture):
        self.game, self.keyboard, self.mouse = game, keyboard, mouse
        self.vision, self.position, self.ocr = vision, position, ocr
        self.matcher = BigMapMatcher(assets)
        self.run_dir, self.guard, self.event = run_dir, guard, event
        self.teleports = 0
        self.country = None
        self.frame_source = capture

    def wait(self, seconds):
        deadline=time.perf_counter()+seconds
        while time.perf_counter()<deadline:
            self.guard()
            time.sleep(min(.01,max(0.,deadline-time.perf_counter())))

    def capture(self):
        self.guard()
        image = self.frame_source()
        write_image(self.run_dir/'last.png', image)
        return image

    def click(self, x, y):
        self.guard()
        w, h = self.game.size()
        self.event('map_click', x=round(x, 1), y=round(y, 1))
        self.mouse.click_client(round(x*w/1920), round(y*h/1080))
        self.wait(.45)

    def key(self, key):
        self.guard()
        self.keyboard.hold(key, 70)
        self.wait(.7)

    def lines(self, image, rect):
        x, y, x1, y1 = rect
        normalized = cv2.resize(image, (1920, 1080))
        return self.ocr.lines(normalized[y:y1, x:x1])

    def gameplay(self):
        """Close map/detail/menu overlays, verify gameplay before navigation."""
        for _ in range(4):
            deadline = time.perf_counter()+2
            while time.perf_counter() < deadline:
                image = self.capture()
                if self.vision.hud_score(image) >= .8:
                    return image
                self.wait(.1)
            self.key('ESC')
        raise RuntimeError('Could not return from map to gameplay')

    def open_map(self):
        image = self.capture()
        if self.vision.hud_score(image) >= .8:
            self.key('M')
            # Reopening recenters on the player, even if the previous map
            # visit selected another country. That selection is no longer true.
            self.country = None
        image = self.capture()
        if self.vision.hud_score(image) >= .8:
            raise RuntimeError('Map did not open')
        return image

    def select_country(self, country):
        image = self.capture()
        rect = (1100, 110, 1910, 970)
        countries = ['蒙德', '璃月', '稻妻', '须弥', '枫丹', '纳塔', '至冬', '挪德卡莱']
        lines = self.lines(image, rect)
        for attempt in range(3):
            if sum(any(c == line.text.strip() for c in countries) for line in lines) >= 2:
                break
            # The observed four-point star at the bottom-right opens this menu.
            self.click(1840, 1015)
            deadline = time.perf_counter()+2
            while time.perf_counter() < deadline:
                image = self.capture()
                lines = self.lines(image, rect)
                if sum(any(c == line.text.strip() for c in countries) for line in lines) >= 2:
                    break
                self.wait(.1)
        found = next((line for line in lines if line.text.strip() == country and line.confidence >= .8), None)
        if found is None:
            raise ValueError(f'Country menu did not expose {country}: {[line.text for line in lines]}')
        x0, y0, x1, y1 = found.box
        self.click(rect[0]+(x0+x1)/2, rect[1]+(y0+y1)/2)
        # Selecting the already-current country can leave its menu open.
        lines = self.lines(self.capture(), rect)
        if sum(any(c == line.text.strip() for c in countries) for line in lines) >= 2:
            self.key('ESC')
        self.country = country
        self.event('map_country', country=country)

    def focus(self, portal: Teleport):
        detail_zooms = 0
        for attempt in range(14):
            image = self.capture()
            registration = self.matcher.measure(image)
            x, y = registration.project(portal.x, portal.z)
            self.event('map_registration', portal=portal.id, projected=[x, y], inliers=registration.inliers,
                       error=registration.reprojection_error, coverage=registration.coverage)
            if 400 <= x <= 1400 and 150 <= y <= 950:
                # Snap only within a small neighborhood of the coordinate projection.
                normalized = cv2.resize(image, (1920, 1080))
                center = landmark_center(normalized, x, y)
                if center is None:
                    # The player arrow can cover the cyan landmark core. A
                    # registered coordinate is enough for a reversible selection
                    # probe; the actual destination name must then be observed.
                    self.click(x, y)
                    choices = self.lines(self.capture(), (1250, 80, 1910, 850))
                    if any(portal.name in line.text and line.confidence >= .85
                           for line in choices):
                        self.event('map_target_identified',portal=portal.id,
                                   name=portal.name,method='registered_selection')
                        return
                    self.key('ESC')
                    if self.vision.hud_score(self.capture()) >= .8:
                        self.open_map()
                        continue
                    if abs(x-900) > 120 or abs(y-520) > 120:
                        self.drag_map(image, registration, float(np.clip(900-x, -520, 520)),
                                      float(np.clip(520-y, -330, 330)))
                        self.wait(.45)
                        continue
                    if detail_zooms >= 3:
                        raise ValueError('No visible teleport landmark at the registered coordinate after zooming')
                    w, h = self.game.size()
                    if detail_zooms == 0:
                        # This slider accepts dragging its diamond handle;
                        # clicks on the empty track pass through to the map.
                        track = normalized[475:617, 35:60]
                        hsv = cv2.cvtColor(track, cv2.COLOR_BGR2HSV)
                        bright = cv2.inRange(hsv, (0, 0, 185), (179, 80, 255))
                        _, _, stats, centers = cv2.connectedComponentsWithStats(bright)
                        handles = [(s[4], c) for s, c in zip(stats[1:], centers[1:])
                                   if s[2] >= 10 and 8 <= s[3] <= 30 and s[4] >= 35]
                        if not handles:
                            raise ValueError('Map zoom handle not observed')
                        _, handle = max(handles, key=lambda pair: pair[0])
                        self.guard()
                        self.mouse.drag_client((round((35+handle[0])*w/1920),
                                                round((475+handle[1])*h/1080)),
                                               (round(47*w/1920), round(535*h/1080)))
                    else:
                        self.mouse.scroll_client(round(x*w/1920), round(y*h/1080), 12)
                    detail_zooms += 1
                    self.event('map_zoom', reason='target icon absent',
                               method='slider' if detail_zooms == 1 else 'wheel',
                               detail_attempt=detail_zooms)
                    self.wait(.45)
                    continue
                x, y = center
                write_image(self.run_dir/f'teleport-{portal.id}-map.png', image)
                self.click(x, y)
                return
            w, h = self.game.size()
            if attempt in (5, 10):
                self.guard()
                self.mouse.scroll_client(round(900*w/1920), round(520*h/1080), -4)
                self.event('map_zoom', notches=-4)
            else:
                dx, dy = np.clip(900-x, -520, 520), np.clip(520-y, -330, 330)
                self.drag_map(image, registration, float(dx), float(dy))
            self.wait(.45)
        raise ValueError('Could not bring teleport landmark into view')

    def drag_map(self, image, registration, dx: float, dy: float):
        sx, sy = choose_drag_origin(image, dx, dy)
        w, h = self.game.size()
        write_image(self.run_dir/'map-drag-before.png', image)
        self.guard()
        self.mouse.drag_client((round(sx*w/1920), round(sy*h/1080)),
                               (round((sx+dx)*w/1920), round((sy+dy)*h/1080)))
        self.wait(.5)
        after = self.capture()
        write_image(self.run_dir/'map-drag-after.png', after)
        updated = self.matcher.measure(after)
        anchor = np.float32([[[900, 520]]])
        terrain = cv2.perspectiveTransform(anchor, registration.screen_to_map)
        moved = cv2.perspectiveTransform(terrain, np.linalg.inv(updated.screen_to_map))
        shift = moved[0, 0]-anchor[0, 0]
        self.event('map_drag', dx=dx, dy=dy, start=[sx, sy], observed_shift=shift.tolist())
        if np.linalg.norm(shift) < 8:
            raise ValueError('Map drag produced no observed terrain movement; refusing blind repetition')
        return updated

    def travel(self, portal: Teleport):
        self.event('teleport_start', portal=portal.id, x=portal.x, z=portal.z, country=portal.country)
        try:
            image = self.open_map()
            # Country selection is unnecessary when registration already places
            # the destination in the current viewport, including a selected pin.
            visible = False
            try:
                x, y = self.matcher.measure(image).project(portal.x, portal.z)
                visible = 400 <= x <= 1400 and 150 <= y <= 950
            except ValueError:
                pass
            if not visible and self.country != portal.country:
                self.select_country(portal.country)
            self.focus(portal)
            button_rect = (1450, 850, 1910, 1070)
            button = None
            for _ in range(3):
                image = self.capture()
                lines = self.lines(image, button_rect)
                button = next((line for line in lines if line.text.strip() == '传送' and line.confidence >= .9), None)
                if button:
                    break
                # A cluster of overlapping landmarks first opens a choice list.
                options = self.lines(image, (1250, 250, 1910, 850))
                names = (['七天神像'] if portal.kind == 'Goddess' else
                         ['传送锚点'] if portal.kind == 'TeleportWaypoint' else [portal.name])
                option = next((line for line in options if any(name in line.text for name in names) and line.confidence >= .85), None)
                if option is None:
                    break
                x0, y0, x1, y1 = option.box
                self.click(1250+(x0+x1)/2, 250+(y0+y1)/2)
            if button is None:
                raise ValueError('No verified teleport button; landmark locked or wrong selection')
            write_image(self.run_dir/f'teleport-{portal.id}-button.png', image)
            x0, y0, x1, y1 = button.box
            self.click(button_rect[0]+(x0+x1)/2, button_rect[1]+(y0+y1)/2)
            deadline = time.perf_counter()+45
            stable = 0
            while time.perf_counter() < deadline:
                self.wait(.4)
                image = self.capture()
                stable = stable+1 if self.vision.hud_score(image) >= .8 else 0
                if stable >= 2:
                    break
            else:
                raise RuntimeError('Teleport loading did not return to gameplay')
            self.position.prior = None
            result = self.position.measure(image)
            if result.x is None or distance((result.x, result.z), (portal.arrival_x, portal.arrival_z)) > 35:
                raise ValueError(f'Teleport landing mismatch: {result.as_dict()}')
            self.teleports += 1
            write_image(self.run_dir/f'teleport-{portal.id}-landed.png', image)
            self.event('teleport_verified', portal=portal.id, position=result.as_dict())
            return result
        except ValueError as error:
            self.event('teleport_failed', portal=portal.id, reason=str(error))
            self.gameplay()
            return None
