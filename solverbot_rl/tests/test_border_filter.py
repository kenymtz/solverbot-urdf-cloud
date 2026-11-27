"""Filtro de borde de la cámara de muñeca (perception.BorderFilter y GazeboBackend.object_estimate), sin ROS ni Gazebo.
Las imágenes son sintéticas; la segmentación (color_mask) y la estimación sobre el plano (locate_on_plane) son las reales."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from solverbot_rl.backends.gazebo import GazeboBackend
from solverbot_rl.config import load_config
from solverbot_rl.perception import BorderFilter, touches_border
from test_gazebo_reset import FakeWorld, set_entity_pose  # noqa: F401  (fixture autouse: SetEntityPose sin ROS)

K = np.array([[50.0, 0.0, 48.0], [0.0, 50.0, 48.0], [0.0, 0.0, 1.0]])
CAM = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 0.6], [0, 0, 0, 1.0]])   # mira hacia abajo desde 0.6 m
RED = [0.85, 0.1, 0.1]


def frame(cols=None, rows=None):
    """Imagen 96x96 gris con un rectángulo rojo (filas y columnas semiabiertas); sin argumentos, sin objeto."""
    img = np.full((96, 96, 3), 128, np.uint8)
    if cols is not None:
        img[rows[0]:rows[1], cols[0]:cols[1]] = (217, 25, 25)
    return img


EDGE_100 = frame((0, 10), (40, 50))      # 100 px tocando el borde izquierdo
EDGE_190 = frame((0, 19), (40, 50))      # 190 px tocando el borde
EDGE_200 = frame((0, 20), (40, 50))      # 200 px tocando el borde: en el umbral, se acepta
INNER_100 = frame((40, 50), (40, 50))    # 100 px en el interior
EMPTY = frame()


def mask(n, border=True):
    """Máscara booleana de exactamente n píxeles, tocando el borde izquierdo o en el interior."""
    m = np.zeros((96, 96), bool)
    c0 = 0 if border else 30
    idx = [(40 + i // 20, c0 + i % 20) for i in range(n)]
    m[tuple(np.array(idx).T)] = True
    return m


class FakeCam(GazeboBackend):
    """Solo lo que usa object_estimate: imagen de muñeca, CameraInfo, pose de la cámara y apertura de la pinza."""

    def __init__(self, min_px=200, max_stale=8, gripper=0.035):
        self.obj_rgb, self.table_h, self.obj_half_h = RED, 0.4, 0.02
        self._k, self._img, self._last_est = K, {}, np.zeros(3)
        self.chain = NS(link_pose=lambda frame, js: CAM)
        self.gripper = gripper
        self.border_filter = BorderFilter(min_px, max_stale)

    def joint_positions(self):
        return {'joint7': self.gripper}

    def show(self, img):
        self._img['wrist'] = (0.0, img)
        return self.object_estimate()


# ------------------------------------------------------------------ geometría de la máscara
@pytest.mark.parametrize('rows, cols, expected', [((0, 5), (40, 50), True), ((91, 96), (40, 50), True),
                                                  ((40, 50), (0, 5), True), ((40, 50), (91, 96), True),
                                                  ((40, 50), (40, 50), False)])
def test_toca_el_borde(rows, cols, expected):
    m = np.zeros((96, 96), bool)
    m[rows[0]:rows[1], cols[0]:cols[1]] = True
    assert touches_border(m) is expected


def test_mascara_vacia_no_toca_el_borde():
    assert touches_border(np.zeros((96, 96), bool)) is False


# ------------------------------------------------------------------ decisión del filtro
def test_borde_con_menos_de_200_px_se_rechaza():
    f = BorderFilter(200, 8)
    assert f.accept(mask(199)) is False
    assert f.accept(mask(1)) is False
    assert (f.stale, f.rejected) == (2, 2)


def test_borde_con_200_px_o_mas_se_acepta():
    f = BorderFilter(200, 8)
    assert f.accept(mask(200)) is True
    assert f.accept(mask(600)) is True
    assert (f.stale, f.rejected) == (0, 0)


def test_interior_pequeno_se_acepta():
    assert BorderFilter(200, 8).accept(mask(20, border=False)) is True


def test_desactivado_acepta_todo():
    f = BorderFilter(None, 8)
    assert not f.enabled
    assert all(f.accept(mask(5)) for _ in range(20))
    assert (f.stale, f.rejected) == (0, 0)


def test_tope_de_8_rechazos_seguidos_y_aceptacion_forzada():
    f = BorderFilter(200, 8)
    assert [f.accept(mask(50)) for _ in range(8)] == [False] * 8
    assert f.stale == 8
    assert f.accept(mask(50)) is True                     # 9.ª: aceptada por el tope
    assert (f.stale, f.rejected, f.overrides) == (0, 8, 1)
    assert f.accept(mask(50)) is False                    # el contador volvió a cero: vuelve a rechazar
    assert f.stale == 1


def test_tope_cero_nunca_rechaza():
    f = BorderFilter(200, 0)
    assert f.accept(mask(50)) is True and f.overrides == 1


def test_deteccion_aceptada_pone_el_contador_a_cero():
    f = BorderFilter(200, 8)
    for _ in range(3):
        f.accept(mask(50))
    assert f.accept(mask(20, border=False)) is True
    assert f.stale == 0


def test_reset_del_filtro():
    f = BorderFilter(200, 8)
    for _ in range(9):
        f.accept(mask(50))
    f.reset()
    assert (f.stale, f.rejected, f.overrides) == (0, 0, 0)


# ------------------------------------------------------------------ integración con GazeboBackend.object_estimate
def test_rechazo_equivale_a_sin_deteccion():
    cam = FakeCam()
    p0, ok = cam.show(INNER_100)
    assert ok
    p, ok = cam.show(EDGE_100)
    assert not ok
    assert np.allclose(p, p0) and np.allclose(cam._last_est, p0)   # devuelve y conserva la estimación anterior


def test_backend_acepta_borde_en_el_umbral():
    cam = FakeCam()
    p, ok = cam.show(EDGE_200)
    assert ok and np.allclose(cam._last_est, p)
    assert cam.show(EDGE_190)[1] is False


def test_backend_desactivado_igual_al_original():
    cam = FakeCam(min_px=None)
    for img in (INNER_100, EDGE_100, EDGE_190, EDGE_200):
        p, ok = cam.show(img)
        assert ok and np.allclose(cam._last_est, p)


def test_backend_tope_de_8():
    cam = FakeCam()
    p0, _ = cam.show(INNER_100)
    assert [cam.show(EDGE_100)[1] for _ in range(8)] == [False] * 8
    p, ok = cam.show(EDGE_100)
    assert ok and not np.allclose(p, p0)                  # la 9.ª se usa y actualiza la estimación
    assert cam.show(EDGE_100)[1] is False


def test_pasos_sin_deteccion_no_cambian_el_contador():
    cam = FakeCam()
    for _ in range(3):
        cam.show(EDGE_100)
    assert cam.show(EMPTY)[1] is False                    # sin objeto en el cuadro
    cam.gripper = 0.01                                    # pinza cerrada: la percepción no se actualiza
    assert cam.show(INNER_100)[1] is False
    assert cam.border_filter.stale == 3


def test_reset_del_backend_pone_el_contador_a_cero():
    be = FakeWorld()
    be.border_filter = BorderFilter(200, 8)
    for _ in range(5):
        be.border_filter.accept(mask(50))
    be.run_reset()
    assert (be.border_filter.stale, be.border_filter.rejected) == (0, 0)


def test_misma_secuencia_de_decisiones_que_la_variante_evaluada():
    """La implementación reproduce la regla evaluada en reach (V200, tope 8) sobre una secuencia aleatoria."""
    def reference(events, min_px=200, max_stale=8):
        n, out = 0, []
        for ev in events:
            seen = ev is not None
            cand = seen and ev[0] and ev[1] < min_px
            if cand and n < max_stale:
                n += 1
                out.append(False)
                continue
            if seen:
                n = 0
            out.append(seen)
        return out

    rng = np.random.default_rng(0)
    events = []                                           # evento: None (sin detección) o (toca el borde, píxeles)
    while len(events) < 2000:
        if rng.random() < 0.3:                            # ráfaga: el cubo saliendo del cuadro (borde, pocos píxeles)
            events += [None if rng.random() < 0.15 else (True, int(rng.integers(15, 200)))
                       for _ in range(int(rng.integers(1, 15)))]
        else:
            events.append(None if rng.random() < 0.2 else (bool(rng.random() < 0.6), int(rng.integers(15, 400))))
    f = BorderFilter(200, 8)
    got = [False if ev is None else f.accept(mask(ev[1], border=ev[0])) for ev in events]
    assert got == reference(events)
    assert f.overrides > 0                                # la secuencia ejercita el tope


# ------------------------------------------------------------------ configuración
def test_config_por_defecto_desactivado():
    f = BorderFilter.from_config(load_config())
    assert not f.enabled and f.max_stale == 8


def test_config_activado_por_override():
    f = BorderFilter.from_config(load_config(overrides={'perception.border_filter_min_px': 200}))
    assert f.enabled and (f.min_px, f.max_stale) == (200, 8)


def test_config_sin_seccion_perception_es_compatible():
    assert not BorderFilter.from_config({}).enabled
    assert not BorderFilter.from_config({'perception': None}).enabled


@pytest.mark.parametrize('min_px, max_stale', [(0, 8), (-5, 8), (200.0, 8), ('200', 8), (True, 8), (200, -1), (200, 8.0)])
def test_config_invalida(min_px, max_stale):
    with pytest.raises(ValueError):
        BorderFilter(min_px, max_stale)
