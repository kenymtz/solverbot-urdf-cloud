"""GraspLiftLabelExpert: etiquetador markoviano de grasp/lift, sin ROS ni Gazebo.
Invariancia sin memoria en lazo cerrado (backend cinemático) y una prueba por regla con observaciones sintéticas
construidas con la FK real del URDF."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from solverbot_rl.envs.pick_place import SolverBotPickPlaceEnv
from solverbot_rl.imitation import grasp_lift_label_expert as G
from solverbot_rl.imitation.grasp_lift_label_expert import GraspLiftLabelExpert
from solverbot_rl.imitation.rollout import OBS_DIM, OBS_SLICES, run_episode
from solverbot_rl.kinematics import solve_ik

LIFT = 3                                     # índice del nivel `lift` en pick_place.yaml
PICK = 4                                     # `pick`: mismo objetivo que lift, pero arranca en home (lejos del cubo)


@pytest.fixture(scope='module')
def env():
    # Detector simulado con 2 mm de ruido: con el valor base (1 cm independiente por paso), ningún etiquetador sin
    # memoria converge en cinemático. La invariancia sin memoria vale con cualquier ruido.
    return SolverBotPickPlaceEnv(backend='kinematic', level=LIFT, overrides={'observation.perception_noise_m': 0.002})


@pytest.fixture(scope='module')
def lab(env):
    return GraspLiftLabelExpert(env)


@pytest.fixture(scope='module')
def cube(env, lab):
    """Centro del cubo apoyado (la estimación sobre el plano de la mesa tiene esta altura)."""
    x, y = env.unwrapped.cfg['world']['object']['xy']
    return np.array([x, y, lab.z_grasp - env.unwrapped.cfg['task']['grasp_dz']])


def q_at(env, lab, xyz):
    """Articulaciones del brazo con el TCP en `xyz` y la orientación fija del etiquetador."""
    u = env.unwrapped
    q, err = solve_ik(u.chain, 'tcp_link', u.arm_joints, np.array(u.cfg['robot']['home'], float), np.asarray(xyz, float),
                      lab.R, lab.fixed, rot_weight=0.3, restarts=3, reg=0.002)
    assert err < 0.002
    return q


def make_obs(env, lab, q, q7, est=None, valid=True):
    """Observación de 31 dimensiones con la misma disposición que envs/pick_place.py::_obs."""
    u = env.unwrapped
    t = u.chain.link_pose('tcp_link', {**lab.fixed, **dict(zip(u.arm_joints, q))})
    o = np.zeros(OBS_DIM, np.float32)
    o[OBS_SLICES['q']] = 2 * (q - u.lo) / (u.hi - u.lo) - 1
    o[OBS_SLICES['gripper']] = q7 / lab.g_open * 2 - 1
    o[OBS_SLICES['tcp']], o[OBS_SLICES['tcp_z']] = t[:3, 3], t[:3, 2]
    if est is not None:
        o[OBS_SLICES['obj_rel']] = np.asarray(est) - t[:3, 3]
    o[OBS_SLICES['obj_valid']] = float(valid and est is not None)
    o[OBS_SLICES['goal']] = [0, 0, 1, 0]
    return o


def tcp_after(env, lab, q, a):
    """TCP tras aplicar la acción a q (sin dinámica): hacia dónde manda la etiqueta."""
    u = env.unwrapped
    q2 = np.clip(q + a[:6] * lab.delta, u.lo, u.hi)
    return u.chain.link_pose('tcp_link', {**lab.fixed, **dict(zip(u.arm_joints, q2))})[:3, 3]


def at(env, lab, cube, dx=0.0, dy=0.0, h=0.0):
    """q con el TCP desplazado (dx, dy) del cubo y h sobre la altura de agarre."""
    return q_at(env, lab, [cube[0] + dx, cube[1] + dy, lab.z_grasp + h])


# ------------------------------------------------------------------ propiedad markoviana
def test_invariancia_sin_memoria_en_lazo_cerrado(env):
    """En cada paso de episodios reales, un etiquetador recién creado da EXACTAMENTE la misma etiqueta que el que viene
    corriendo, y repetir la consulta no la cambia (función pura y determinista de la observación)."""
    rules = set()
    for seed, level in ((967100, LIFT), (967101, LIFT), (967102, LIFT), (967300, PICK)):   # pick: arranque en home
        obs, _ = env.reset(seed=seed, options={'level': level})
        running = GraspLiftLabelExpert(env)
        done = False
        while not done:
            a = running.act(obs)
            rules.add(running.last_rule)
            assert np.array_equal(a, GraspLiftLabelExpert(env).act(obs))
            assert np.array_equal(a, running.act(obs))
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    assert {'aproximar', 'aproximar_lejos', 'cerrar', 'levantar'} <= rules   # recorre las fases y el respaldo global


def test_no_consulta_backend_ni_estado_del_entorno(env):
    """Con un 'entorno' que solo tiene constantes y el modelo cinemático, decide igual: no usa nada más."""
    u = env.unwrapped
    bare = NS(unwrapped=NS(cfg=u.cfg, chain=u.chain, arm_joints=u.arm_joints, lo=u.lo, hi=u.hi, delta=u.delta))
    obs, _ = env.reset(seed=967103, options={'level': LIFT})
    assert np.array_equal(GraspLiftLabelExpert(bare).act(obs), GraspLiftLabelExpert(env).act(obs))


def test_run_episode_pasa_la_observacion(env, lab):
    arrays, summary = run_episode(env, 967104, LIFT, act=None, expert=lab)
    assert arrays['exec_expert'].all() and summary['dims_ok'] and not summary['has_nan']


def test_act_sin_observacion_falla(lab):
    with pytest.raises(ValueError):
        lab.act()


# ------------------------------------------------------------------ reglas
def test_aproximar_lejos_sube_y_centra(env, lab, cube):
    q = at(env, lab, cube, dx=0.03, h=0.05)          # |xy| > FUNNEL_XY: objetivo arriba, a menos de FAR (local)
    a, rule = lab.decide(make_obs(env, lab, q, 0.032, cube))
    p0, p1 = tcp_after(env, lab, q, np.zeros(7)), tcp_after(env, lab, q, a)
    assert rule == 'aproximar' and a[6] == -1.0
    assert p1[2] > p0[2] and abs(p1[0] - cube[0]) < abs(p0[0] - cube[0])


def test_aproximar_centrado_baja(env, lab, cube):
    q = at(env, lab, cube, dx=0.002, h=0.05)
    a, rule = lab.decide(make_obs(env, lab, q, 0.032, cube))
    assert rule == 'aproximar' and a[6] == -1.0
    assert tcp_after(env, lab, q, a)[2] < tcp_after(env, lab, q, np.zeros(7))[2] - 0.005


def test_cerrar_alineado_a_la_altura_de_agarre(env, lab, cube):
    q = at(env, lab, cube, dx=0.002, h=0.003)
    a, rule = lab.decide(make_obs(env, lab, q, 0.032, cube))
    assert rule == 'cerrar' and a[6] == 1.0 and not a[:6].any()


def test_histeresis_fisica_del_cierre(env, lab, cube):
    q = at(env, lab, cube, dx=0.006)
    assert lab.decide(make_obs(env, lab, q, 0.032, cube))[1] == 'aproximar'      # abierta: hace falta |xy| < 4 mm
    assert lab.decide(make_obs(env, lab, q, 0.028, cube))[1] == 'cerrar'         # ya cerrando: sigue cerrando
    far = cube + np.array([0.02, 0.0, 0.0])                                      # estimación que saltó 2 cm
    assert lab.decide(make_obs(env, lab, q, 0.028, far))[1] == 'cerrar'          # no reabre a mitad del cierre
    high = at(env, lab, cube, dx=0.006, h=0.02)
    assert lab.decide(make_obs(env, lab, high, 0.028, cube))[1] == 'aproximar'   # fuera de la altura de agarre: no


def test_cierre_con_la_estimacion_congelada(env, lab, cube):
    q = at(env, lab, cube, dx=0.001)
    assert lab.decide(make_obs(env, lab, q, 0.0245, cube, valid=False))[1] == 'cerrar'


def test_umbral_de_contacto(env, lab, cube):
    q = at(env, lab, cube, dx=0.001)
    assert lab.decide(make_obs(env, lab, q, G.Q7_CONTACT + 0.0005, cube))[1] == 'cerrar'
    assert lab.decide(make_obs(env, lab, q, G.Q7_CONTACT - 0.0005, cube))[1] == 'levantar'


def test_levantar_lento_cerca_de_la_mesa(env, lab, cube):
    q = at(env, lab, cube, h=0.003)
    a, rule = lab.decide(make_obs(env, lab, q, 0.020, cube, valid=False))
    dz = tcp_after(env, lab, q, a)[2] - tcp_after(env, lab, q, np.zeros(7))[2]
    assert rule == 'levantar' and a[6] == 1.0 and 0.0 < dz <= G.SLOW_STEP + 0.0005


def test_levantar_rapido_mas_arriba(env, lab, cube):
    q = at(env, lab, cube, h=0.04)
    a, rule = lab.decide(make_obs(env, lab, q, 0.020, cube, valid=False))
    dz = tcp_after(env, lab, q, a)[2] - tcp_after(env, lab, q, np.zeros(7))[2]
    assert rule == 'levantar' and 0.005 < dz <= G.STEP + 0.0005


def test_sostener_a_la_altura_absoluta(env, lab, cube):
    q = at(env, lab, cube, h=G.H_LIFT)
    a, rule = lab.decide(make_obs(env, lab, q, 0.020, cube, valid=False))
    assert rule == 'sostener' and a[6] == 1.0 and not a[:6].any()


def test_reintento_cerrada_sin_objeto_sube_cerrada(env, lab, cube):
    q = at(env, lab, cube, h=0.05)
    a, rule = lab.decide(make_obs(env, lab, q, 0.001, cube, valid=False))
    assert rule == 'reintento_subir' and a[6] == 1.0
    assert tcp_after(env, lab, q, a)[2] > tcp_after(env, lab, q, np.zeros(7))[2]


def test_reintento_abre_solo_por_encima_de_la_altura_de_subida(env, lab, cube):
    high, top = at(env, lab, cube, h=G.H_RETRY + 0.005), at(env, lab, cube, h=G.H_LIFT)
    a, rule = lab.decide(make_obs(env, lab, high, 0.010, cube, valid=False))
    assert rule == 'reintento_abrir' and a[6] == -1.0 and not a[:6].any()
    assert lab.decide(make_obs(env, lab, top, 0.010, cube, valid=False))[1] == 'sostener'   # no confunde con soltar


def test_buscar_sin_estimacion(env, lab, cube):
    q = at(env, lab, cube, h=0.05)
    a, rule = lab.decide(make_obs(env, lab, q, 0.032, est=None))
    assert rule == 'buscar' and a[6] == -1.0
    assert tcp_after(env, lab, q, a)[2] > tcp_after(env, lab, q, np.zeros(7))[2]


def test_respaldo_global_lleva_el_tcp_a_la_zona_cercana(env, lab, cube):
    """Desde home (a más de FAR del objetivo) los pasos son articulares hacia la IK global. Aplicándolos, el TCP entra
    en la zona cercana y el etiquetador pasa a la aproximación local. Un paso articular no acerca necesariamente en
    línea recta: se verifica el resultado de la secuencia, no cada paso."""
    u = env.unwrapped
    q = np.array(u.cfg['robot']['home'], float)
    goal = np.array([cube[0], cube[1], lab.z_grasp + lab.h_pre])               # embudo arriba: |xy| > FUNNEL_XY
    assert np.linalg.norm(goal - tcp_after(env, lab, q, np.zeros(7))) > G.FAR
    obs = make_obs(env, lab, q, 0.032, cube)
    a0, rule = lab.decide(obs)
    assert rule == 'aproximar_lejos' and a0[6] == -1.0
    assert np.array_equal(lab.decide(obs)[0], a0)                              # determinista
    for _ in range(80):
        a, rule = lab.decide(make_obs(env, lab, q, 0.032, cube))
        if rule != 'aproximar_lejos':
            break
        q = np.clip(q + a[:6] * lab.delta, u.lo, u.hi)
    assert rule == 'aproximar'
    assert np.linalg.norm(goal - tcp_after(env, lab, q, np.zeros(7))) <= G.FAR


def test_cerca_del_objetivo_no_usa_el_respaldo(env, lab, cube):
    q = at(env, lab, cube, dx=0.03, h=0.05)                                    # a menos de FAR del objetivo
    assert lab.decide(make_obs(env, lab, q, 0.032, cube))[1] == 'aproximar'


def test_rescata_el_arranque_en_home_de_g0(env):
    """Semilla 964005: en G0 el nivel arrancó en home y la IK local quedó trabada en el tope de joint5. En cinemático
    se reproduce (sin respaldo no termina) y con el respaldo levanta el cubo."""
    assert not run_episode(env, 964005, LIFT, act=None, expert=GraspLiftLabelExpert(env, far=None))[1]['success']
    assert run_episode(env, 964005, LIFT, act=None, expert=GraspLiftLabelExpert(env))[1]['success']


def test_usa_la_version_simetrica_mas_cercana(env, lab, cube):
    """Con la muñeca en la orientación girada 180°, el paso conserva esa versión en lugar de girar media vuelta."""
    u = env.unwrapped
    flipped = lab.Rs[1]
    q, err = solve_ik(u.chain, 'tcp_link', u.arm_joints, np.array(u.cfg['robot']['home'], float),
                      np.array([cube[0], cube[1], lab.z_grasp + 0.05]), flipped, lab.fixed, rot_weight=0.3, restarts=3,
                      reg=0.002)
    assert err < 0.002
    a, rule = lab.decide(make_obs(env, lab, q, 0.032, cube))
    q2 = np.clip(q + a[:6] * lab.delta, u.lo, u.hi)
    r2 = u.chain.link_pose('tcp_link', {**lab.fixed, **dict(zip(u.arm_joints, q2))})[:3, :3]
    ang = lambda a_, b_: np.degrees(np.arccos(np.clip((np.trace(a_.T @ b_) - 1) / 2, -1, 1)))  # noqa: E731
    assert rule == 'aproximar' and ang(r2, flipped) < 10.0 and ang(r2, lab.R) > 170.0


def test_orientacion_fija_valida():
    for g in ((0.0, 0.0, 1.0), (20.0, np.pi / 2, -1.0)):
        r = G.grasp_rotation(*g)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(r), 1.0)
        assert abs(r[2, 1]) < 1e-12                       # eje de cierre horizontal
        assert r[2, 2] == pytest.approx(-np.cos(np.radians(g[0])))
