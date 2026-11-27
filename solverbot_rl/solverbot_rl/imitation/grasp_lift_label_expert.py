"""Etiquetador MARKOVIANO para `grasp`/`lift` (solo imitación).

OPCIONAL: solo se usa con `--labeler grasp_lift`. No reemplaza ni modifica ScriptedExpert (experto por defecto) y no
cambia el entorno, la física, la recompensa, la observación (31), la acción (7) ni los criterios de éxito.

Motivo: ScriptedExpert tiene estado oculto en `grasp`/`lift`. Guarda la fase, elige la orientación una vez por episodio
con el yaw VERDADERO del cubo, consume waypoints de descenso planificados al inicio, cuenta los pasos de apriete
(SQUEEZE_STEPS) y sube hasta `lift_start` + 10 cm. Para un mismo estado observado da etiquetas distintas según la
historia, y el yaw no forma parte de la observación. DAgger necesita etiquetas que sean función del estado: lo mismo
que rompió la Fase B de `reach`.

`decide(obs)` es una función PURA y determinista de la observación de 31 dimensiones que recibe la política, de
constantes de la tarea y del modelo cinemático del URDF (la misma propiocepción que tiene el robot real). Las
constantes son la altura de la mesa y del cubo, `grasp_dz`, `pregrasp_height` y la apertura de precierre. No consulta
el backend ni el estado interno del entorno. La IK usa semilla fija.

Magnitudes que se derivan de la observación:
  q     brazo medido (desnormalizado con los límites del URDF)
  q7    apertura medida de cada dedo (pinza normalizada x precierre)
  tcp   TCP por FK;  h = tcp_z - z_agarre, con z_agarre = mesa + media altura del cubo + grasp_dz
  est   estimación del cubo = obj_rel + tcp. Con los dedos por debajo de 25 mm la cámara de muñeca queda ciega y el
        entorno conserva la última estimación (est congelada). Sin ninguna estimación todavía, obj_rel = 0.

Reglas (se aplica la primera que se cumple):
  R1 reintento  q7 < 3 mm (cerrada sin objeto), o q7 < 24 mm por encima de H_RETRY.
                  Por debajo de H_RETRY: subir con la pinza cerrada hasta H_RETRY_TARGET.
                  Por encima: abrir, sin mover el brazo.
                  Abrir solo arriba evita confundir "abriendo tras fallar" con "cerrando sobre el cubo": con una sola
                  observación de q7 no se distinguen.
  R2 agarre     3 mm <= q7 < 24 mm (dedos cerrados por debajo del umbral de la cámara). Seguir cerrando y subir en
                  vertical hasta z_agarre + H_LIFT (altura ABSOLUTA). En los primeros SLOW_ZONE sube SLOW_STEP por
                  paso, lo que deja actuar el apriete sin contador; después, STEP por paso. Arriba, quieto.
  R0 búsqueda   Sin estimación del cubo: pinza abierta y subir hasta H_RETRY_TARGET para verlo.
  R3 cierre     A la altura de agarre (|h| < Z_TOL) y alineado (|xy| < XY_TOL): cerrar, sin mover el brazo.
                  Histéresis física: si la pinza ya empezó a cerrar a esa altura (q7 < Q7_CLOSING), seguir cerrando
                  sin mirar la estimación. El estado de los dedos, observable, hace de memoria: una estimación ruidosa
                  no reabre la pinza a mitad del cierre. Tras un reintento la pinza llega abierta del todo, porque
                  abre por encima de H_RETRY.
  R4 embudo     Pinza abierta, objetivo (est_xy, z_agarre + f(|xy|) x altura de pre-agarre). f vale 0 con
                  |xy| <= XY_TOL y 1 con |xy| >= FUNNEL_XY: baja solo cuando está centrado.

Orientación FIJA (`grasp`: inclinación, yaw del eje de cierre en la base, signo), que no depende del yaw del cubo. La
pinza es simétrica: la misma orientación girada 180° sobre el eje de aproximación da un agarre idéntico. En cada paso
se usa la de las dos que la IK alcanza con MENOS movimiento articular desde q. Es función del estado medido y evita
girar la muñeca hasta su tope: medido en cinemático, desde la pose de arranque la otra versión exigía 116° y
`joint6` llegaba a su límite.
Paso del brazo: IK local desde q hacia un punto a lo sumo a STEP del TCP. La acción es (q_ik - q) / delta, escalada en
bloque y no por eje, para conservar la dirección cartesiana.
Respaldo LEJOS del objetivo (R4 y R0, con |objetivo - TCP| > FAR): paso en espacio articular hacia una solución de IK
GLOBAL del objetivo. Esa solución se calcula siempre desde la misma semilla (la pose home, con reinicios de semilla
fija), así que es función solo del objetivo, igual que la regla lejos/cerca de ScriptedExpert. Preferencia fija:
la orientación principal si es alcanzable, si no la simétrica.
Medido en G0: desde un arranque en home, la IK local quedó trabada con joint5 en su tope a 67–69 mm del objetivo; en
los 28 episodios exitosos la distancia nunca pasó de 53 mm, así que FAR = 60 mm no cambia esos casos.
"""
from __future__ import annotations

import numpy as np

from ..kinematics import solve_ik
from .rollout import OBS_SLICES

XY_TOL, Z_TOL, FUNNEL_XY = 0.004, 0.006, 0.02                     # m
Q7_CLOSED, Q7_CONTACT, Q7_CLOSING = 0.003, 0.024, 0.0295          # m (apertura de cada dedo)
# m sobre z_agarre. Con la orientación fija se alcanzan 0,12 m en toda la grilla de ±5 cm (0,11 en una esquina;
# tools/reach_heights.py): sostener a 7,5 cm (el éxito de `lift` pide 6 cm de subida), reintentar por encima de 9 cm
# y subir a 10 cm para abrir.
H_LIFT, H_RETRY, H_RETRY_TARGET = 0.075, 0.09, 0.10
SLOW_ZONE, SLOW_STEP, STEP = 0.01, 0.002, 0.01                    # m
DEFAULT_GRASP = (20.0, np.pi / 2, -1.0)   # (inclinación °, yaw del eje de cierre rad, signo)
# Elegida antes de G0 entre las 28 de expert.grasp_rotations(0), en cinemático y con semillas de desarrollo
# 967000–967019: solo esta y la de 30° alcanzan las 25 posiciones de la grilla de ±5 cm. En lazo cerrado, con el
# detector simulado de 2 mm y la versión simétrica más cercana, 20/20 frente a 16/20. La vertical no alcanza ninguna.
IK_POS_TOL, IK_ROT_TOL = 0.002, 5.0       # m, °: la IK del paso alcanza la orientación candidata
FAR = 0.06                                # m: más lejos, respaldo de IK global (G0: éxitos <= 53 mm, trabados a 67 mm)


def grasp_rotation(tilt_deg: float, psi: float, sgn: float = 1.0) -> np.ndarray:
    """Orientación del TCP (columnas x, y = eje de cierre, z = aproximación), con la misma construcción que
    expert.grasp_rotations: eje de cierre horizontal con yaw `psi` en la base y aproximación inclinada `tilt_deg`
    alrededor de ese eje (signo `sgn`)."""
    zw = np.array([0.0, 0.0, 1.0])
    c = np.array([np.cos(psi), np.sin(psi), 0.0])
    h = np.cross(zw, c)
    th = np.radians(tilt_deg)
    a = -np.cos(th) * zw + np.sin(th) * sgn * h
    return np.column_stack([np.cross(c, a), c, a])


class GraspLiftLabelExpert:
    """Etiquetador sin estado: `act(obs)` = `decide(obs)[0]`. `last_rule` es solo diagnóstico (nunca se lee)."""

    observation_based = True            # imitation.rollout.run_episode le pasa la observación

    def __init__(self, env, grasp: tuple = DEFAULT_GRASP, far: float | None = FAR):
        u = env.unwrapped
        cfg = u.cfg
        self.far = far                                           # None: sin respaldo global (solo para comparar)
        self.home = np.asarray(cfg['robot']['home'], float)      # semilla FIJA de la IK global
        self.chain, self.arm_joints = u.chain, list(u.arm_joints)
        self.lo, self.hi = np.asarray(u.lo, float), np.asarray(u.hi, float)
        self.delta = float(u.delta)
        self.g_open = float(cfg['robot']['gripper_open'])
        self.fixed = {'torso_lift_joint': cfg['robot']['lift']}
        tk = cfg['task']
        z_obj = tk['table_height'] + cfg['world']['object']['size'][2] / 2
        self.z_grasp = z_obj + tk.get('grasp_dz', 0.0)
        self.h_pre = z_obj + tk['pregrasp_height'] - self.z_grasp
        self.grasp = tuple(float(v) for v in grasp)
        self.R = grasp_rotation(*self.grasp)
        self.Rs = (self.R, self.R @ np.diag([-1.0, -1.0, 1.0]))   # la misma, girada 180° sobre el eje de aproximación
        self.last_rule: str | None = None

    def reset(self):
        self.last_rule = None

    # ------------------------------------------------------------------------------------------------ observación
    def decode(self, obs):
        """(q, q7, tcp, est | None) a partir de la observación de 31 dimensiones."""
        o = np.asarray(obs, float)
        q = self.lo + (o[OBS_SLICES['q']] + 1.0) / 2.0 * (self.hi - self.lo)
        q7 = (float(o[OBS_SLICES['gripper']][0]) + 1.0) / 2.0 * self.g_open
        tcp = o[OBS_SLICES['tcp']]
        rel = o[OBS_SLICES['obj_rel']]
        est = rel + tcp if np.any(rel != 0.0) else None
        return q, q7, tcp, est

    # ------------------------------------------------------------------------------------------------ decisión
    def decide(self, obs) -> tuple[np.ndarray, str]:
        q, q7, tcp, est = self.decode(obs)
        h = float(tcp[2] - self.z_grasp)
        if q7 < Q7_CLOSED or (q7 < Q7_CONTACT and h > H_RETRY):
            if h <= H_RETRY:
                return self._move(q, tcp, [tcp[0], tcp[1], self.z_grasp + H_RETRY_TARGET], +1.0), 'reintento_subir'
            return self._hold(-1.0), 'reintento_abrir'
        if q7 < Q7_CONTACT:
            z_goal = self.z_grasp + H_LIFT
            if abs(z_goal - tcp[2]) < 0.002:
                return self._hold(+1.0), 'sostener'
            cap = SLOW_STEP if h < SLOW_ZONE else STEP
            return self._move(q, tcp, [tcp[0], tcp[1], z_goal], +1.0, max_step=cap), 'levantar'
        if est is None:
            return self._approach(q, tcp, [tcp[0], tcp[1], self.z_grasp + H_RETRY_TARGET], 'buscar')
        exy = float(np.linalg.norm(est[:2] - tcp[:2]))
        if abs(h) < Z_TOL and (exy < XY_TOL or q7 < Q7_CLOSING):
            return self._hold(+1.0), 'cerrar'
        frac = float(np.clip((exy - XY_TOL) / (FUNNEL_XY - XY_TOL), 0.0, 1.0))
        return self._approach(q, tcp, [est[0], est[1], self.z_grasp + frac * self.h_pre], 'aproximar')

    def _approach(self, q, tcp, goal, rule: str):
        """Pinza abierta hacia `goal`: paso local cerca; lejos (> far), paso articular hacia la IK global."""
        if self.far is not None and float(np.linalg.norm(np.asarray(goal, float) - tcp)) > self.far:
            return self._move_global(q, goal, -1.0), rule + '_lejos'
        return self._move(q, tcp, goal, -1.0), rule

    def act(self, obs=None) -> np.ndarray:
        if obs is None:
            raise ValueError('GraspLiftLabelExpert decide desde la observación: use act(obs)')
        a, self.last_rule = self.decide(obs)
        return a

    # ------------------------------------------------------------------------------------------------ acciones
    def _move(self, q, tcp, goal, grip: float, max_step: float = STEP) -> np.ndarray:
        d = np.asarray(goal, float) - tcp
        n = float(np.linalg.norm(d))
        target = tcp + (d if n <= max_step else d / n * max_step)
        best = None
        for rot in self.Rs:
            qk, err = solve_ik(self.chain, 'tcp_link', self.arm_joints, q, target, rot, self.fixed, rot_weight=0.3,
                               reg=0.02)
            r = self.chain.link_pose('tcp_link', {**self.fixed, **dict(zip(self.arm_joints, qk))})[:3, :3]
            rot_err = float(np.degrees(np.arccos(np.clip((np.trace(r.T @ rot) - 1.0) / 2.0, -1.0, 1.0))))
            key = (not (err < IK_POS_TOL and rot_err < IK_ROT_TOL), float(np.abs(qk - q).sum()))
            if best is None or key < best[0]:
                best = (key, qk)
        raw = (best[1] - q) / self.delta
        return np.append(raw / max(1.0, float(np.max(np.abs(raw)))), grip).astype(np.float32)

    def _move_global(self, q, goal, grip: float) -> np.ndarray:
        """Paso articular acotado hacia la IK global de `goal`, calculada desde la semilla fija `home` (no depende de q
        ni de la historia). Primera orientación alcanzable en el orden fijo (principal, simétrica); si ninguna lo es,
        la de menor error."""
        best = None
        for i, rot in enumerate(self.Rs):
            qg, err = solve_ik(self.chain, 'tcp_link', self.arm_joints, self.home, np.asarray(goal, float), rot,
                               self.fixed, rot_weight=0.3, restarts=3, reg=0.002)
            r = self.chain.link_pose('tcp_link', {**self.fixed, **dict(zip(self.arm_joints, qg))})[:3, :3]
            rot_err = float(np.degrees(np.arccos(np.clip((np.trace(r.T @ rot) - 1.0) / 2.0, -1.0, 1.0))))
            key = (not (err < IK_POS_TOL and rot_err < IK_ROT_TOL), i, err)
            if best is None or key < best[0]:
                best = (key, qg)
        raw = (best[1] - q) / self.delta
        return np.append(raw / max(1.0, float(np.max(np.abs(raw)))), grip).astype(np.float32)

    @staticmethod
    def _hold(grip: float) -> np.ndarray:
        a = np.zeros(7, np.float32)
        a[6] = grip
        return a
