"""Backend Gazebo Harmonic (ROS 2 Jazzy) por rclpy: comandos a ros2_control, tiempo simulado controlado
paso a paso y sensores reales de la simulación.

Requisitos: `ros2 launch solverbot_sim sim.launch.py world:=pick_place_training headless:=true cameras:=false
camera_profile:=train` ya en marcha en el MISMO ROS_DOMAIN_ID / GZ_PARTITION (scripts/run_sim.sh lo hace).

Sincronización: al conectarse, el backend espera a que los controladores estén activos y PAUSA el mundo; cada `advance(dt)` pide `multi_step` iteraciones de física por
/world/<w>/control y espera a que /clock, /joint_states y las imágenes alcancen el nuevo instante.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from ..gripper import coupled_finger_targets, is_squeezing
from ..kinematics import UrdfChain
from ..perception import BorderFilter, color_mask, locate_on_plane
from .base import Backend

try:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from ros_gz_interfaces.srv import ControlWorld, SetEntityPose
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import Float64MultiArray, String
    from tf2_msgs.msg import TFMessage
except ImportError as exc:  # pragma: no cover - sin ROS (p. ej. CI o el backend cinemático)
    rclpy = None
    _IMPORT_ERROR = exc


def _stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def _image_to_np(msg) -> np.ndarray:
    if msg.encoding in ('32FC1',):
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]


class GazeboBackend(Backend):
    physical = True
    base_max_age = 0.02                         # s de tiempo simulado: antigüedad máxima de una pose de base verificada
    base_tol = (0.005, np.radians(0.5), np.radians(0.5))   # reset: error de xy (m), yaw e inclinación (rad)
    arm_still_speed = 0.01                      # rad/s (m/s en el torso): por debajo el brazo cuenta como quieto
    arm_still_steps = 10                        # pasos de 0.1 s: espera máxima de 1 s simulado

    def __init__(self, cfg: dict, world: str = 'pick_place_training', images: tuple[str, ...] = (),
                 perception: bool = True, timeout: float = 30.0):
        if rclpy is None:
            raise RuntimeError(f'GazeboBackend requiere ROS 2 Jazzy (rclpy, ros_gz_interfaces): {_IMPORT_ERROR}')
        self.cfg = cfg
        self.world = world
        self.obj_name = cfg['world']['object']['name']
        self.obj_rgb = cfg['world']['object']['rgb']
        self.obj_half_h = cfg['world']['object']['size'][2] / 2
        self.table_h = cfg['task']['table_height']
        self.physics_step = cfg['world']['physics_step']
        self.arm_joints = cfg['robot']['arm_joints']
        self.want_images = set(images)
        self.use_perception = perception
        self.border_filter = BorderFilter.from_config(cfg)     # desactivado si perception.border_filter_min_px es null
        self.timeout = timeout
        self.max_image_age = 0.2                # s de tiempo simulado
        self._g_logic = cfg['robot']['gripper_open']
        self.grip_squeeze = cfg['robot'].get('gripper_squeeze', 0.002)
        self.grip_coupling_dt = cfg['robot'].get('gripper_coupling_dt', 0.02)
        self.stale_images = 0
        self.stale_joint_states = 0             # pasos cuya muestra articular quedó > 40 ms detrás (diagnóstico)
        self._lock = threading.Lock()
        self._clock = 0.0
        self._js: dict[str, float] = {}
        self._js_vel: dict[str, float] = {}
        self._js_t = -1.0
        self._obj_pose: np.ndarray | None = None
        self._base_pose: np.ndarray | None = None      # 4x4 base del robot en el mundo (verdad)
        self._base_q = np.array([0.0, 0.0, 0.0, 1.0])  # su orientación (x, y, z, w)
        self._base_t = -1.0                            # y su sello de tiempo simulado
        self._img: dict[str, tuple[float, np.ndarray]] = {}
        self._k: np.ndarray | None = None
        self._urdf: str | None = None

        if not rclpy.ok():
            # Sin los manejadores de señales de rclpy: con ellos, SIGINT/SIGTERM apagan el contexto ROS a mitad de una
            # llamada de servicio. La parada limpia la gestiona train.py (termina el paso, guarda checkpoint, cierra).
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node('solverbot_rl_env', parameter_overrides=[Parameter('use_sim_time', value=True)])
        n = self.node
        be = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_arm = n.create_publisher(Float64MultiArray, '/arm_position_controller/commands', 10)
        self.pub_grip = n.create_publisher(Float64MultiArray, '/gripper_position_controller/commands', 10)
        self.pub_lift = n.create_publisher(Float64MultiArray, '/lift_position_controller/commands', 10)
        self.pub_head = n.create_publisher(Float64MultiArray, '/head_position_controller/commands', 10)
        n.create_subscription(Clock, '/clock', self._on_clock, be)
        n.create_subscription(JointState, '/joint_states', self._on_js, 10)
        n.create_subscription(TFMessage, f'/model/{self.obj_name}/pose', self._on_poses, be)
        n.create_subscription(TFMessage, '/model/robot_v3/pose', self._on_poses, be)
        n.create_subscription(String, '/robot_description', lambda m: setattr(self, '_urdf', m.data), latched)
        topics = {'head': '/camera/camera/color/image_raw', 'depth': '/camera/camera/aligned_depth_to_color/image_raw',
                  'wrist': '/wrist_camera/image_raw'}
        # Percepción del objeto: cámara de muñeca (la D435 de cabeza queda tapada por la placa superior de la columna
        # al mirar la mesa de costado; ver docs/HALLAZGOS.md)
        need = set(self.want_images) | ({'wrist'} if perception else set())
        for key in need:
            n.create_subscription(Image, topics[key], lambda m, k=key: self._on_img(k, m), be)
        if perception:
            n.create_subscription(CameraInfo, '/wrist_camera/camera_info', self._on_info, be)
        self.cli_ctrl = n.create_client(ControlWorld, f'/world/{world}/control')
        self.cli_pose = n.create_client(SetEntityPose, f'/world/{world}/set_pose')
        self.exec = MultiThreadedExecutor(num_threads=2)
        self.exec.add_node(n)
        self._spin = threading.Thread(target=self.exec.spin, daemon=True)
        self._spin.start()

        for cli in (self.cli_ctrl, self.cli_pose):
            if not cli.wait_for_service(timeout_sec=timeout):
                raise TimeoutError(f'Servicio {cli.srv_name} no disponible: ¿está corriendo sim.launch.py?')
        run = ControlWorld.Request()
        run.world_control.pause = False         # por si quedó en pausa de una conexión anterior
        self._call(self.cli_ctrl, run)
        self._wait(lambda: self._urdf is not None and self._js, 'robot_description y /joint_states')
        self.chain = UrdfChain(self._urdf)
        self._last_est = np.zeros(3)
        # Si la observación usa cámaras (imágenes o percepción), sus datos deben existir de verdad: no se entrena en
        # silencio con observaciones vacías.
        for key in sorted(need):
            self._wait(lambda k=key: k in self._img, f'imágenes de la cámara "{key}" (¿sensores/render activos?)',
                       timeout=60.0)
        if perception:
            self._wait(lambda: self._k is not None, 'CameraInfo de la cámara de muñeca', timeout=60.0)
        # El launch arranca el mundo corriendo (los spawners necesitan ciclos de control para activar los
        # controladores); a partir de aquí el tiempo solo avanza con advance().
        self._wait_controllers()
        req = ControlWorld.Request()
        req.world_control.pause = True
        self._call(self.cli_ctrl, req)

    def _wait_controllers(self):
        from controller_manager_msgs.srv import ListControllers
        cli = self.node.create_client(ListControllers, '/controller_manager/list_controllers')
        need = {'joint_state_broadcaster', 'arm_position_controller', 'gripper_position_controller',
                'lift_position_controller', 'head_position_controller'}
        t0 = time.monotonic()
        while True:
            if cli.wait_for_service(timeout_sec=1.0):
                res = self._call(cli, ListControllers.Request())
                if need <= {c.name for c in res.controller if c.state == 'active'}:
                    return
            if time.monotonic() - t0 > 180:
                raise TimeoutError(f'Controladores no activos: {need}')
            time.sleep(0.5)

    # ----------------------------------------------------------------------------------- callbacks
    def _on_clock(self, m):
        self._clock = m.clock.sec + m.clock.nanosec * 1e-9

    def _on_js(self, m):
        with self._lock:
            self._js.update(zip(m.name, m.position))
            self._js_vel = dict(zip(m.name, m.velocity))    # sin velocidades queda vacío: no se confía en datos viejos
            self._js_t = _stamp(m)

    def _on_poses(self, m):
        for t in m.transforms:
            p, q = t.transform.translation, t.transform.rotation
            if t.child_frame_id == self.obj_name:
                self._obj_pose = np.array([p.x, p.y, p.z])
                self._obj_yaw_w = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
            elif t.child_frame_id == 'robot_v3':
                x, y, z, w = q.x, q.y, q.z, q.w
                m4 = np.eye(4)
                m4[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
                m4[:3, 3] = [p.x, p.y, p.z]
                self._base_q = np.array([x, y, z, w])
                self._base_pose = m4
                self._base_t = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9

    def _on_img(self, key, m):
        self._img[key] = (_stamp(m), _image_to_np(m))

    def _on_info(self, m):
        self._k = np.array(m.k, float).reshape(3, 3)

    def _wait(self, cond, what, timeout=None):
        t0 = time.monotonic()
        while not cond():
            if time.monotonic() - t0 > (timeout or self.timeout):
                raise TimeoutError(f'Tiempo de espera agotado: {what}; reloj={self._clock:.3f} '
                                   f'joint_states={self._js_t:.3f}')
            time.sleep(0.002)

    def _call(self, cli, req):
        fut = cli.call_async(req)
        self._wait(fut.done, cli.srv_name)
        return fut.result()

    # ----------------------------------------------------------------------------------- interfaz
    def _pub(self, pub, values):
        pub.publish(Float64MultiArray(data=[float(v) for v in values]))

    def command(self, arm_q, gripper):
        """Una sola orden lógica de pinza (objetivo de joint7). Se aplica a ambos dedos (gripper_servo:=dual) con la
        ley de acoplamiento de solverbot_rl.gripper, recalculada en cada subpaso de advance()."""
        self._pub(self.pub_arm, arm_q)
        self._g_logic = float(gripper)
        self._send_fingers()

    def _send_fingers(self):
        js = self._js
        t7, t8 = coupled_finger_targets(self._g_logic, js.get('joint7', self._g_logic), js.get('joint8', -self._g_logic),
                                        self.grip_squeeze)
        self._pub(self.pub_grip, [t7, t8])

    def advance(self, dt):
        """Avanza dt. Mientras la pinza aprieta, en subpasos de grip_coupling_dt para que el acoplamiento de los
        dedos actúe a 50 Hz (el entorno sigue viendo un único paso de dt)."""
        js = self._js
        if is_squeezing(self._g_logic, js.get('joint7', 0.0), js.get('joint8', 0.0), self.grip_squeeze):
            n = max(1, int(round(dt / self.grip_coupling_dt)))
            for _ in range(n):
                self._send_fingers()
                self._advance_once(dt / n, images=False)
            t_end = self._clock
            t0 = time.monotonic()
            while self._js_t < t_end - 0.04 and time.monotonic() - t0 < 2.0:
                time.sleep(0.002)
            self.stale_joint_states += int(self._js_t < t_end - 0.04)
            self._advance_once(0.0, images=True)
        else:
            self._advance_once(dt, images=True)

    def _advance_once(self, dt, images=True):
        if dt <= 0.0:
            self._wait_images(self._clock)
            return
        req = ControlWorld.Request()
        req.world_control.pause = True
        req.world_control.multi_step = max(1, int(round(dt / self.physics_step)))
        t_goal = self._clock + dt - 0.5 * self.physics_step
        # Pasos normales (0.1 s): la muestra articular debe ser al menos dt/2 más nueva. Subpasos del acoplamiento de
        # la pinza (0.02 s): solo se espera el reloj; en 20 ms puede no llegar ninguna muestra nueva (observado) y la
        # ley de centrado usa la última disponible. advance() comprueba la frescura al final del paso completo.
        js_goal = self._js_t + 0.5 * dt if images else -np.inf
        time.sleep(0.003)                       # deja salir los comandos publicados antes de avanzar
        self._call(self.cli_ctrl, req)
        # joint_state_broadcaster publica en ciclos de control y puede ir hasta ~36 ms detrás de /clock: se exige un
        # estado articular NUEVO (posterior al paso), no una tolerancia absoluta respecto del reloj
        self._wait(lambda: self._clock >= t_goal and self._js_t >= js_goal,
                   f'avance del tiempo simulado (dt={dt}, objetivo reloj {t_goal:.3f} / joint_states {js_goal:.3f})')
        if images:
            self._wait_images(t_goal)

    def _wait_images(self, t_goal):
        # Imágenes: con render por CPU, Gazebo puede saltear cuadros. Se espera un cuadro reciente un tiempo acotado
        # y, si no llega, se usa el último y se cuenta como imagen vieja (info['stale_images'] en el entorno).
        self.stale_images = 0
        for key in self._img:
            t0 = time.monotonic()
            while self._img[key][0] < t_goal - self.max_image_age and time.monotonic() - t0 < 2.0:
                time.sleep(0.002)
            self.stale_images += int(self._img[key][0] < t_goal - self.max_image_age)

    def _base(self):
        self._wait(lambda: self._base_pose is not None, 'pose de robot_v3 en /model/robot_v3/pose')
        return self._base_pose.copy()

    def set_pose_in_base(self, name, xyz, yaw=0.0):
        """Ubica un modelo con coordenadas relativas a la base del robot (la base puede haberse desplazado)."""
        b = self._base()
        w = b @ np.append(np.asarray(xyz, float), 1.0)
        return self.set_pose(name, [w[0], w[1], xyz[2]], yaw + float(np.arctan2(b[1, 0], b[0, 0])))

    def set_pose(self, name, xyz, yaw=0.0, quat=None):
        """Pide la pose al simulador. `success` solo dice que el pedido se aceptó, no que el modelo haya quedado ahí."""
        req = SetEntityPose.Request()
        req.entity.name = name
        req.entity.type = 2                     # MODEL
        req.pose.position.x, req.pose.position.y, req.pose.position.z = map(float, xyz)
        o = req.pose.orientation
        o.x, o.y, o.z, o.w = map(float, quat if quat is not None else (0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)))
        return self._call(self.cli_pose, req).success

    def _fresh_base(self):
        """Avanza y devuelve la pose de la base: en pausa no se publica, tras set_pose _base_pose sigue siendo la anterior."""
        for attempt in range(5):                # tópico best-effort: si se perdió la última muestra, un paso más
            self.advance(0.1)
            try:
                self._wait(lambda: self._clock - self._base_t <= self.base_max_age, 'pose reciente de robot_v3', timeout=1.0)
                return self._base_pose.copy()
            except TimeoutError:
                if attempt == 4:
                    raise

    def _base_error(self, b):
        """Error de la pose b respecto de la aparición (origen, yaw 0): xy (m), yaw e inclinación (rad)."""
        return (float(np.linalg.norm(b[:2, 3])), abs(float(np.arctan2(b[1, 0], b[0, 0]))),
                float(np.arccos(np.clip(b[2, 2], -1.0, 1.0))))

    def _base_ok(self, b):
        return all(e <= tol for e, tol in zip(self._base_error(b), self.base_tol))

    def _arm_error(self, arm_q, lift):
        q = np.array([self._js.get(j, 0.0) for j in self.arm_joints])
        return float(max(np.max(np.abs(q - arm_q)), abs(self._js.get('torso_lift_joint', 0) - lift)))

    def _arm_speed(self):
        with self._lock:                        # sin datos de velocidad no se puede afirmar que esté quieto
            return max(abs(self._js_vel.get(j, np.inf)) for j in (*self.arm_joints, 'torso_lift_joint'))

    def _wait_arm_still(self, arm_q, lift):
        """Entrar en la banda de posición no implica estar quieto: la inercia residual desliza la base recién reubicada
        (medido: 0.66 mm y 0.18° en 1 de 30 resets). Si no se detiene a tiempo, falla sin reubicar."""
        for _ in range(self.arm_still_steps):
            self.advance(0.1)
            self.reset_error = self._arm_error(arm_q, lift)
            if self._arm_speed() <= self.arm_still_speed and self.reset_error < 0.02:
                return
        raise RuntimeError(f'reset: el brazo no se aquietó (velocidad {self._arm_speed():.3f}, error {self.reset_error:.3f})')

    def _return_base(self):
        """Devuelve la base a su pose de aparición (el mundo de entrenamiento la crea en el origen) y lo verifica."""
        for _ in range(3):
            b = self._base()
            # Solo se corrigen x, y, yaw: forzar roll=pitch=0 la hace reacomodarse a su inclinación de reposo y girar ~0.7°
            # (medido, a cualquier altura de suelta). Con z e inclinación actuales no hay aterrizaje.
            x, y, z, w = self._base_q
            yaw = np.arctan2(b[1, 0], b[0, 0])
            c, s = np.cos(yaw / 2), np.sin(yaw / 2)
            self.set_pose('robot_v3', [0.0, 0.0, float(b[2, 3])],
                          quat=(c * x + s * y, c * y - s * x, c * z - s * w, c * w + s * z))
            b = self._fresh_base()
            if self._base_ok(b):
                return
        raise RuntimeError(f'reset: la base no volvió a su pose de aparición (xy, yaw, inclinación: {self._base_error(b)})')

    def reset(self, rng, obj_xy, obj_yaw, arm_q, gripper, lift, head):
        # Se lleva el robot a la pose inicial con sus controladores (sin teletransportar articulaciones). Recién con el
        # brazo quieto se devuelve la base a su pose de aparición: el regreso del brazo es lo que la desliza (medido: hasta
        # ~20 mm y 3.5°, con joint1 saturado a 5 rad/s). Por último se ubica el objeto: el estado anterior no se arrastra.
        xy, yaw, tilt = self._base_error(self._base())
        # Derivada o volcada: se la suelta desde 1 cm antes de mover el brazo. Un escalón rápido puede dejar una
        # articulación clavada contra su tope, ignorando las órdenes; el impacto de la caída la libera y un
        # teletransporte sin impacto no (medido con joint1). La deriva no causa el bloqueo: solo activa la suelta.
        if xy > 0.01 or yaw > np.radians(1) or tilt > self.base_tol[2]:
            self.set_pose('robot_v3', [0.0, 0.0, 0.01], 0.0)
            self.advance(0.4)
        self.set_pose_in_base(self.obj_name, [obj_xy[0], -0.8, self.obj_half_h + 0.002], obj_yaw)   # al piso, lejos
        self._pub(self.pub_lift, [lift])
        self._pub(self.pub_head, [head['pan_joint'], head['tilt_joint']])
        self.command(arm_q, gripper)
        self.reset_error = np.inf
        for _ in range(150):                    # hasta 15 s simulados
            self.advance(0.1)
            self.reset_error = self._arm_error(arm_q, lift)
            if self.reset_error < 0.02:
                break
        if self.reset_error >= 0.02:
            raise RuntimeError(f'reset: el robot no alcanzó la pose inicial (error {self.reset_error:.3f} rad/m)')
        self._wait_arm_still(arm_q, lift)
        self._return_base()
        self.set_pose_in_base(self.obj_name, [obj_xy[0], obj_xy[1], self.table_h + self.obj_half_h + 0.003], obj_yaw)
        self.advance(0.2)                       # el objeto se asienta sobre la mesa (0.3 s con el paso de _fresh_base)
        b = self._fresh_base()
        if not self._base_ok(b):
            raise RuntimeError(f'reset: la base se movió tras reubicarla (xy, yaw, inclinación: {self._base_error(b)})')
        self._last_est = np.zeros(3)
        self.border_filter.reset()

    def object_yaw_truth(self):
        b = self._base()
        return float(getattr(self, '_obj_yaw_w', 0.0) - np.arctan2(b[1, 0], b[0, 0]))

    def world_xy_to_base(self, xy):
        b = self._base()
        return (np.linalg.inv(b) @ np.array([xy[0], xy[1], 0.0, 1.0]))[:2]

    def joint_positions(self):
        with self._lock:
            return dict(self._js)

    def object_pose_truth(self):
        """Posición real del objeto en el frame de la BASE del robot (como la FK del TCP)."""
        self._wait(lambda: self._obj_pose is not None, f'pose de {self.obj_name} en /model/{self.obj_name}/pose')
        b = self._base()
        return (np.linalg.inv(b) @ np.append(self._obj_pose, 1.0))[:3]

    def object_estimate(self):
        """Estimación con la cámara de muñeca sobre el plano de la mesa. Solo se actualiza con la pinza abierta
        (con el objeto agarrado la hipótesis 'apoyado en la mesa' no vale); si no, devuelve la última.
        Con el filtro de borde activo, una detección descartada se trata igual que "sin detección"."""
        js = self.joint_positions()
        if 'wrist' not in self._img or js.get('joint7', 0.0) < 0.025:
            return self._last_est.copy(), False
        cam = self.chain.link_pose('wrist_sim_camera_optical_frame', js)
        rgb = self._img['wrist'][1]
        p = locate_on_plane(rgb, self._k, cam, self.obj_rgb, self.table_h + self.obj_half_h)
        if p is None:
            return self._last_est.copy(), False
        if self.border_filter.enabled and not self.border_filter.accept(color_mask(rgb, self.obj_rgb)):
            return self._last_est.copy(), False
        self._last_est = p
        return p.copy(), True

    def images(self):
        return {k: v[1] for k, v in self._img.items() if k in self.want_images}

    def close(self):
        # Quitar el nodo del executor antes de detenerlo evita futuros pendientes sobre entidades destruidas
        # ("cannot use Destroyable because destruction was requested").
        self.exec.remove_node(self.node)
        self.exec.shutdown(timeout_sec=2.0)
        self._spin.join(timeout=2.0)
        self.node.destroy_node()
        rclpy.try_shutdown()
