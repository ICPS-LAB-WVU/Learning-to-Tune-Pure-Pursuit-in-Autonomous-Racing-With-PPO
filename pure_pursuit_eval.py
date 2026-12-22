"""Joint PPO evaluator. One outstanding prediction, independent pose callback."""
import csv
import math
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped, PointStamped
from nav_msgs.msg import Odometry
from stable_baselines3 import PPO
from .paper_control import LOW, HIGH, command_speed, observation, smooth, steer, teacher


class PurePursuit(Node):
    def __init__(self):
        super().__init__("pure_pursuit_rl_eval")
        def param(name, default):
            return self.declare_parameter(name, default).value

        self.profile = param("profile", "yasmarina")
        self.real = self.profile == "hardware"
        self.cap = param("hardware_cap", 2.0)
        self.timeout = param("timeout", .5)
        if not 0 < self.timeout <= 2:
            raise ValueError("Invalid timeout")
        track = np.loadtxt(param("track", ""), delimiter=";", skiprows=3)
        self.points = track[:, 1:3]
        self.k = track[:, 4]
        self.speed_ref = [command_speed(v, self.profile, self.cap) for v in track[:, 5]]
        if not np.isfinite(track[:, 1:6]).all() or len(track) < 13:
            raise ValueError("Invalid raceline")
        self.model = PPO.load(param("model", ""), device="cpu")
        space = self.model.action_space
        if (self.model.observation_space.shape != (5,) or space.shape != (2,)
                or not np.allclose(space.low, LOW) or not np.allclose(space.high, HIGH)):
            raise ValueError("Checkpoint must implement Eq. 1 and 2")
        # Only load trusted SB3 artifacts. No dummy env or statistics update.
        with open(param("stats", ""), "rb") as f:
            self.norm = pickle.load(f)
        if not self.norm.norm_obs or self.norm.obs_rms.mean.shape != (5,):
            raise ValueError("Expected five-channel VecNormalize")
        self.norm.training = False
        self.prev = np.array([1., .7])
        self.latest = None
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.speed_time = self.pose_time = -math.inf
        self.total = self.fallback = self.events = 0
        self.in_teacher = False
        self.log = Path(param("log", f"joint-{time.time_ns()}.csv")).open("x", newline="", buffering=1)
        self.writer = csv.writer(self.log)
        self.writer.writerow("time,v,k0,k1,k2,dk,raw_L,raw_g,L,g,steering,speed_cmd,teacher,age".split(","))
        self.drive = self.create_publisher(AckermannDriveStamped, "/drive", 1)
        self.target = self.create_publisher(PointStamped, "pp_target", 1)
        self.actions = self.create_publisher(PointStamped, "pp_action", 1)
        if self.real:
            self.create_subscription(Odometry, param("speed_topic", "/odom"), self.velocity, 1)
            self.create_subscription(PoseStamped, "/pf/viz/inferred_pose", self.pose, 1)
        else:
            self.create_subscription(Odometry, "/ego_racecar/odom", self.pose, 1)
        self.create_timer(.05, self.watchdog)

    def velocity(self, msg):
        self.v = float(msg.twist.twist.linear.x)
        self.speed_time = time.monotonic()

    def send(self, speed=0., angle=0.):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(angle)
        self.drive.publish(msg)

    def watchdog(self):
        if time.monotonic()-min(self.pose_time, self.speed_time) > self.timeout:
            self.send()

    def predict(self, obs):
        action, _ = self.model.predict(self.norm.normalize_obs(obs), deterministic=True)
        return np.asarray(action, dtype=float)

    def pose(self, msg):
        if not self.real:
            self.velocity(msg)
        now = self.pose_time = time.monotonic()
        if now-self.speed_time > self.timeout:
            return self.send()
        p = msg.pose if self.real else msg.pose.pose
        xy = np.array([p.position.x, p.position.y])
        q = p.orientation
        if not np.isfinite([*xy, self.v, q.x, q.y, q.z, q.w]).all():
            return self.send()
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        i = int(np.argmin(np.linalg.norm(self.points-xy, axis=1)))
        obs = observation(self.v, self.k, i)
        if self.future is not None and self.future.done():
            try:
                a = self.future.result()
                if now-self.started <= self.timeout:
                    self.prev = smooth(a, self.prev)
                    self.latest = (self.started, a, self.prev)
            except Exception as err:
                self.get_logger().error(str(err))
                self.latest = None
            self.future = None
        if self.future is None:
            self.started = now
            self.future = self.pool.submit(self.predict, obs)
        age = now-self.latest[0] if self.latest else math.inf
        fallback = age > self.timeout
        if fallback:
            raw, applied = (None, None), teacher(self.v)
        else:
            _, raw, applied = self.latest
        self.total += 1
        self.fallback += int(fallback)
        self.events += int(fallback and not self.in_teacher)
        self.in_teacher = fallback
        try:
            angle, target = steer(self.points, i, xy, yaw, applied)
        except ValueError:
            return self.send()
        speed = self.speed_ref[i]
        self.send(speed, angle)
        for pub, pair, frame in [(self.target, target, msg.header.frame_id),
                                 (self.actions, applied, "")]:
            point = PointStamped()
            point.header.stamp = msg.header.stamp
            point.header.frame_id = frame
            point.point.x, point.point.y = map(float, pair)
            pub.publish(point)
        self.writer.writerow([now, *obs, *raw, *applied, angle, speed, int(fallback), age])


def main(args=None):
    rclpy.init(args=args)
    node = PurePursuit()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.send()
        node.get_logger().info(f"Teacher {node.fallback}/{node.total}, events={node.events}")
        node.pool.shutdown(wait=False)
        node.log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
