#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced ARiADNE RL Planner ROS Node

This is the main ROS node for the enhanced planner with:
- 6D spectral features
- Skeleton-guided graph generation
- Temporal decay guidepost
- Enhanced PolicyNet

Usage:
    roslaunch enhanced_rl_planner enhanced_rl_planner.launch
"""

import warnings
warnings.simplefilter("ignore", UserWarning)

import rospy
import rospkg
import numpy as np
import torch
import os
import time
from std_msgs.msg import Float32, Header
from nav_msgs.msg import OccupancyGrid
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point, PointStamped
from visualization_msgs.msg import Marker
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2

# Import enhanced modules
from enhanced_agent import EnhancedAgent
from enhanced_model import PolicyNet
from utils import *
import enhanced_parameter as parameter


class EnhancedRunner:
    """
    Enhanced RL Planner Runner for ROS.

    This runner uses the enhanced agent with 6D spectral features.
    """

    def __init__(self):
        self.map_info = None
        self.device = 'cpu'
        self.step = 0

        # Visualization
        self.publish_graph = rospy.get_param('~publish_graph', True)
        self.publish_spectral = rospy.get_param('~publish_spectral', True)

        # Map related parameters
        parameter.CELL_SIZE = rospy.get_param('~map_resolution', parameter.CELL_SIZE)
        parameter.FREE = rospy.get_param('~map_free_value', parameter.FREE)
        parameter.OCCUPIED = rospy.get_param('~map_occupied_value', parameter.OCCUPIED)
        parameter.UNKNOWN = rospy.get_param('~map_unknown_value', parameter.UNKNOWN)

        # Utility related
        parameter.SENSOR_RANGE = rospy.get_param('~sensor_range', parameter.SENSOR_RANGE)
        parameter.UTILITY_RANGE = rospy.get_param('~utility_range_factor', 0.5) * parameter.SENSOR_RANGE
        parameter.MIN_UTILITY = rospy.get_param('~min_utility', parameter.MIN_UTILITY)
        parameter.FRONTIER_CELL_SIZE = rospy.get_param('~frontier_downsample_factor', 1) * parameter.CELL_SIZE

        # Graph related
        parameter.NODE_RESOLUTION = rospy.get_param('~node_resolution', parameter.NODE_RESOLUTION)
        parameter.CLUSTER_RANGE = rospy.get_param('~frontier_cluster_range', parameter.CLUSTER_RANGE)
        parameter.THR_NEXT_WAYPOINT = rospy.get_param('~next_waypoint_threshold', parameter.THR_NEXT_WAYPOINT)
        parameter.THR_GRAPH_HARD_UPDATE = rospy.get_param('~hard_update_threshold', parameter.THR_GRAPH_HARD_UPDATE)

        # Replanning related
        parameter.THR_TO_WAYPOINT = rospy.get_param('~waypoint_threshold', parameter.THR_TO_WAYPOINT)
        parameter.AVOID_OSCILLATION = rospy.get_param('~avoid_waypoint_oscillation', parameter.AVOID_OSCILLATION)
        parameter.ENABLE_SAVE_MODE = rospy.get_param('~enable_save_mode', parameter.ENABLE_SAVE_MODE)
        frequency = rospy.get_param('~replanning_frequency', 2.5)

        # Enhanced parameters
        parameter.SPECTRAL_UPDATE_INTERVAL = rospy.get_param('~spectral_update_interval', parameter.SPECTRAL_UPDATE_INTERVAL)

        # Network model file (use enhanced checkpoint)
        self.model_file = rospy.get_param('~model_file', 'enhanced_checkpoint.pth')

        # Robot coordination wrt map frame
        self.robot_location = None
        self.robot_cell = None

        # Initialize robot planner
        self.robot = None
        self.init_agent()
        self.start = None

        # Waypoint
        self.next_waypoint_list = []
        self.history_waypoint_list = []
        self.next_waypoint = None

        # Position history for stuck detection
        self.position_history = []  # List of (step, robot_location) tuples
        self.stuck_count = 0  # Consecutive steps without meaningful movement

        # Anti-oscillation: track recently selected node indices
        self.recent_node_selections = []  # List of recently selected node indices
        self.RECENT_NODE_MEMORY = 6  # Remember last N selections
        # Oscillation pair blacklist: {(nodeA, nodeB): step_added} pairs to avoid
        self.oscillation_blacklist = {}  # Maps (min_idx, max_idx) -> step when added
        self.BLACKLIST_EXPIRY_STEPS = 20  # Blacklist entries expire after N steps

        # Termination status
        self.done = False

        # Save mode
        self.save_mode = False

        # Subscribers
        rospy.Subscriber('/projected_map', OccupancyGrid, self.get_map_callback, queue_size=1)
        rospy.Subscriber('/state_estimation', Odometry, self.get_loc_callback, queue_size=1)

        # Publishers
        self.waypoint_pub = rospy.Publisher('/way_point', PointStamped, queue_size=1)
        self.run_time_pub = rospy.Publisher('/runtime', Float32, queue_size=1)
        self.edge_pub = rospy.Publisher('/edge', Marker, queue_size=1)
        self.node_pub = rospy.Publisher('/node', PointCloud2, queue_size=1)
        self.frontier_pub = rospy.Publisher('/frontier', PointCloud2, queue_size=1)

        # Enhanced publishers for spectral features
        self.bridge_pub = rospy.Publisher('/bridge_points', Marker, queue_size=1)
        self.cluster_pub = rospy.Publisher('/cluster_markers', Marker, queue_size=1)
        self.cluster_cloud_pub = rospy.Publisher('/cluster_labels', PointCloud2, queue_size=1)

        # Wait for map and robot location
        rospy.loginfo("Enhanced RL Planner: Waiting for map and robot location...")
        while self.map_info is None or self.robot_location is None:
            pass
        rospy.loginfo("Enhanced RL Planner: Initialized successfully!")

        rate = rospy.Rate(20)
        rospy.Timer(rospy.Duration(1 / frequency), self.run)
        try:
            rate.sleep()
            rospy.spin()
        except KeyboardInterrupt:
            pass

    def get_map_callback(self, msg):
        """Process incoming occupancy grid map."""
        delta = msg.info.resolution
        map_origin_x = msg.info.origin.position.x
        map_origin_y = msg.info.origin.position.y

        map_width = msg.info.width
        map_height = msg.info.height
        ros_map = np.array(np.array(msg.data).reshape(map_height, map_width).astype(np.int8))

        # CRITICAL DIAGNOSTIC: Check resolution mismatch
        if not hasattr(self, '_resolution_logged') or self._resolution_logged != delta:
            self._resolution_logged = delta
            rospy.logwarn("=" * 70)
            rospy.logwarn("[MAP RESOLUTION CHECK]")
            rospy.logwarn(f"  ROS map resolution: {delta} m/pixel (from OccupancyGrid)")
            rospy.logwarn(f"  Parameter CELL_SIZE: {parameter.CELL_SIZE} m/pixel (hardcoded)")
            if abs(delta - parameter.CELL_SIZE) > 0.01:
                rospy.logwarn(f"  *** MISMATCH DETECTED! ***")
                rospy.logwarn(f"  Difference: {abs(delta - parameter.CELL_SIZE):.3f} m/pixel")
                rospy.logwarn(f"  This may cause coordinate conversion errors!")
                rospy.logwarn(f"  Recommendation: Set CELL_SIZE = {delta} in enhanced_parameter.py")
            else:
                rospy.logwarn(f"  Resolution match OK")
            rospy.logwarn(f"  Map size: {map_width} x {map_height} = {map_width * map_height} pixels")
            rospy.logwarn(f"  Map physical size: {map_width * delta:.1f}m x {map_height * delta:.1f}m")

            # Count map values
            unique, counts = np.unique(ros_map, return_counts=True)
            value_dict = dict(zip(unique, counts))
            rospy.logwarn(f"  Map value distribution:")
            for val, count in sorted(value_dict.items()):
                pct = 100.0 * count / (map_width * map_height)
                if val == 0:
                    rospy.logwarn(f"    FREE (0): {count} pixels ({pct:.1f}%)")
                elif val == 100:
                    rospy.logwarn(f"    OCCUPIED (100): {count} pixels ({pct:.1f}%)")
                elif val == -1:
                    rospy.logwarn(f"    UNKNOWN (-1): {count} pixels ({pct:.1f}%)")
                else:
                    rospy.logwarn(f"    Value {val}: {count} pixels ({pct:.1f}%)")
            rospy.logwarn("=" * 70)

        # Padding the map with unknown area
        pad_size = int(parameter.NODE_RESOLUTION // parameter.CELL_SIZE + 1)
        processed_map = np.pad(ros_map, ((pad_size, pad_size), (pad_size, pad_size)),
                              'constant', constant_values=parameter.UNKNOWN)
        map_origin_x -= delta * pad_size
        map_origin_y -= delta * pad_size
        robot_belief_map = processed_map

        self.map_info = MapInfo(robot_belief_map, map_origin_x, map_origin_y, delta)

    def get_loc_callback(self, msg):
        """Process incoming robot odometry."""
        if self.map_info is None:
            return
        self.robot_location = np.around(np.array([msg.pose.pose.position.x, msg.pose.pose.position.y]), 1)

        if self.start is None:
            x = np.array([(self.robot_location[0] // parameter.NODE_RESOLUTION) * parameter.NODE_RESOLUTION,
                         (self.robot_location[0] // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION])
            y = np.array([(self.robot_location[1] // parameter.NODE_RESOLUTION) * parameter.NODE_RESOLUTION,
                         (self.robot_location[1] // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION])
            t1, t2 = np.meshgrid(x, y)
            candidate_starts = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
            dis_robot = np.linalg.norm(candidate_starts - self.robot_location, axis=1)
            sorted_candidate_starts = candidate_starts[np.argsort(dis_robot)]

            for start in sorted_candidate_starts:
                if is_free(start, self.map_info):
                    self.start = start
                    break

            assert self.start is not None, rospy.logwarn("Cannot find valid start point")

            self.start = np.around(self.start, 1)
            rospy.loginfo(f"Enhanced RL Planner: Start location at {self.start}")
            rospy.loginfo(f"Enhanced RL Planner: Robot location at {self.robot_location}")

        self.robot_cell = get_cell_position_from_coords(self.robot_location, self.map_info)

    def _snap_to_nearest_node(self, target_position):
        """
        Find the nearest graph node to a target position.
        Ensures waypoints are always existing graph nodes.
        """
        if hasattr(self, 'robot') and self.robot.node_coords is not None and len(self.robot.node_coords) > 0:
            distances = np.linalg.norm(self.robot.node_coords - np.array(target_position), axis=1)

            # Prefer nodes with positive utility
            if self.robot.utility is not None and len(self.robot.utility) == len(self.robot.node_coords):
                # Among nodes with utility > 0, find nearest
                has_utility = self.robot.utility > 0
                if np.any(has_utility):
                    utility_distances = distances.copy()
                    utility_distances[~has_utility] = np.inf
                    nearest_idx = np.argmin(utility_distances)
                    return self.robot.node_coords[nearest_idx].copy()

            # Fallback: just nearest node
            nearest_idx = np.argmin(distances)
            return self.robot.node_coords[nearest_idx].copy()

        # No graph nodes available, return original position
        return np.array(target_position)

    def _find_anti_oscillation_waypoint(self, forbidden_node_index):
        """
        Find an alternative waypoint to avoid A-B oscillation.

        When the model selects a node we just came from, choose the best
        connected neighbor with highest utility that isn't the forbidden node.

        Args:
            forbidden_node_index: Node index to avoid (the backtracking target)

        Returns:
            (location, node_index) tuple, or None if no alternative found
        """
        if not hasattr(self, 'robot') or self.robot.graph_edges is None:
            return None

        current_str = str(self.robot.current_index)
        if current_str not in self.robot.graph_edges:
            return None

        best_node = None
        best_utility = -1

        for neighbor_str in self.robot.graph_edges[current_str]:
            neighbor_idx = int(neighbor_str)
            # Skip the forbidden node and self
            if neighbor_idx == forbidden_node_index or neighbor_idx == self.robot.current_index:
                continue
            if self.robot.utility is not None and neighbor_idx < len(self.robot.utility):
                util = self.robot.utility[neighbor_idx]
                if util > best_utility:
                    best_utility = util
                    best_node = neighbor_idx

        if best_node is not None and self.robot.node_coords is not None:
            return self.robot.node_coords[best_node].copy(), best_node

        return None

    def _is_node_recently_selected(self, node_index):
        """Check if a node was recently selected as a waypoint."""
        return node_index in self.recent_node_selections

    def _add_to_recent_selections(self, node_index):
        """Record a node as recently selected."""
        self.recent_node_selections.append(node_index)
        if len(self.recent_node_selections) > self.RECENT_NODE_MEMORY:
            self.recent_node_selections.pop(0)

    def _is_oscillation_pair(self, from_node, to_node):
        """Check if (from_node, to_node) is a known oscillation pair."""
        pair = (min(from_node, to_node), max(from_node, to_node))
        if pair in self.oscillation_blacklist:
            added_step = self.oscillation_blacklist[pair]
            if self.step - added_step > self.BLACKLIST_EXPIRY_STEPS:
                # Expired - remove and allow
                del self.oscillation_blacklist[pair]
                return False
            return True
        return False

    def _add_oscillation_pair(self, nodeA, nodeB):
        """Add an oscillation pair to the blacklist with current step."""
        pair = (min(nodeA, nodeB), max(nodeA, nodeB))
        self.oscillation_blacklist[pair] = self.step
        rospy.logwarn(f"[AntiOsc] Blacklisted oscillation pair: {nodeA} <-> {nodeB} "
                     f"(expires after step {self.step + self.BLACKLIST_EXPIRY_STEPS})")

    def _find_distant_high_utility_node(self, exclude_nodes=None):
        """
        Find a distant node with high utility to escape local loops.

        When multi-step planning loops in a local cluster, this method finds
        the best node that is far enough away to make meaningful progress.

        Args:
            exclude_nodes: Set of node indices to avoid (the loop nodes)

        Returns:
            (location, node_index) tuple, or None if no good alternative found
        """
        if not hasattr(self, 'robot') or self.robot.node_coords is None:
            return None
        if self.robot.utility is None:
            return None

        exclude = exclude_nodes or set()
        robot_loc = self.robot_location
        best_node = None
        best_score = -1

        for i in range(len(self.robot.node_coords)):
            if i in exclude:
                continue
            util = self.robot.utility[i] if i < len(self.robot.utility) else 0
            if util <= 0:
                continue

            node_loc = self.robot.node_coords[i]
            dist = np.linalg.norm(node_loc - robot_loc)

            # Must be far enough to make progress
            if dist < parameter.THR_NEXT_WAYPOINT:
                continue

            # Score: prefer high utility, penalize extreme distance
            score = util
            if score > best_score:
                best_score = score
                best_node = i

        if best_node is not None:
            return self.robot.node_coords[best_node].copy(), best_node
        return None

    def waypoint_wrapper(self, loc):
        """Wrap waypoint into ROS message."""
        way_point = PointStamped()
        way_point.header.frame_id = "map"
        way_point.header.stamp = rospy.Time.now()
        way_point.point.x = loc[0]
        way_point.point.y = loc[1]
        return way_point

    def init_agent(self):
        """Initialize the enhanced agent with 6D PolicyNet."""
        rospy.loginfo("Enhanced RL Planner: Initializing agent...")

        # Create enhanced PolicyNet with 6D input
        policy_net = PolicyNet(parameter.INPUT_DIM, parameter.EMBEDDING_DIM).to(self.device)

        # Load model weights
        model_folder = os.path.join(rospkg.RosPack().get_path('enhanced_rl_planner'), 'scripts/model')
        model_file = os.path.join(model_folder, self.model_file)

        if os.path.exists(model_file):
            rospy.loginfo(f"Enhanced RL Planner: Loading model from {model_file}")
            checkpoint = torch.load(model_file, map_location=self.device)
            policy_net.load_state_dict(checkpoint['policy_model'])
            rospy.loginfo("Enhanced RL Planner: Model loaded successfully!")
        else:
            rospy.logwarn(f"Enhanced RL Planner: Model file not found at {model_file}")
            rospy.logwarn("Enhanced RL Planner: Using randomly initialized weights")

        # Create enhanced agent
        self.robot = EnhancedAgent(policy_net, self.device, self.publish_graph)

    def run(self, event=None):
        """Main planning loop."""
        t1 = time.time()

        # No more planning if exploration is completed
        if self.done:
            return

        try:
            self._run_impl(t1)
        except Exception as e:
            import traceback
            rospy.logerr(f"[Enhanced RL Planner] EXCEPTION in run(): {e}")
            rospy.logerr(traceback.format_exc())

    def _run_impl(self, t1):
        """Internal implementation of the planning loop (wrapped with error handling)."""

        # Handle save mode
        if self.save_mode:
            if np.linalg.norm(self.next_waypoint - self.robot_location) > parameter.THR_TO_WAYPOINT:
                return
            else:
                if len(self.next_waypoint_list) > 0:
                    next_waypoint = self.next_waypoint_list.pop(0)
                    while (check_collision(self.robot_location, np.array(next_waypoint), self.map_info) is False
                           and np.linalg.norm(self.robot_location - np.array(next_waypoint)) < (parameter.THR_NEXT_WAYPOINT + parameter.NODE_RESOLUTION)
                           and len(self.next_waypoint_list) > 0):
                        next_waypoint = self.next_waypoint_list.pop(0)
                    self.next_waypoint = next_waypoint

                    self.history_waypoint_list.append((self.next_waypoint[0], self.next_waypoint[1]))
                    waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                    self.waypoint_pub.publish(waypoint_msg)

                    run_time = Float32()
                    run_time.data = time.time() - t1
                    self.run_time_pub.publish(run_time)
                    return
                else:
                    self.save_mode = False
                    rospy.logwarn("Enhanced RL Planner: Switch back to RL")

        # Check and solve oscillation (A-B-A-B pattern)
        if parameter.AVOID_OSCILLATION and len(self.history_waypoint_list) > 4:
            # Use rounded coordinates for comparison to handle floating point issues
            def round_wp(wp):
                return (round(wp[0], 1), round(wp[1], 1))

            recent_4 = [round_wp(wp) for wp in self.history_waypoint_list[-4:]]
            if (recent_4[3] == recent_4[1] and recent_4[2] == recent_4[0]):
                rospy.logwarn(f"[Warning] Oscillation detected! Pattern: {recent_4}")
                # Force move to a frontier to break the loop
                if hasattr(self, 'robot') and self.robot.frontier is not None and len(self.robot.frontier) > 0:
                    frontiers_array = np.array(list(self.robot.frontier)).reshape(-1, 2)

                    # Choose NEAREST frontier OUTSIDE oscillation area
                    # Previous logic chose furthest, leading to 88m jumps!
                    oscillation_center = np.array([(recent_4[0][0] + recent_4[1][0])/2,
                                                   (recent_4[0][1] + recent_4[1][1])/2])
                    oscillation_radius = max(
                        np.linalg.norm(np.array(recent_4[0]) - oscillation_center),
                        np.linalg.norm(np.array(recent_4[1]) - oscillation_center)
                    ) + 5.0  # Add 5m margin

                    # Calculate distances to robot
                    robot_pos = self.robot_location
                    distances_to_robot = np.linalg.norm(frontiers_array - robot_pos, axis=1)
                    distances_to_osc = np.linalg.norm(frontiers_array - oscillation_center, axis=1)

                    # Filter: frontiers OUTSIDE oscillation area
                    valid_mask = distances_to_osc > oscillation_radius

                    if np.any(valid_mask):
                        # Choose nearest valid frontier
                        valid_distances = distances_to_robot[valid_mask]
                        nearest_valid_idx = np.argmin(valid_distances)
                        target_frontier = frontiers_array[valid_mask][nearest_valid_idx]
                        target_dist = valid_distances[nearest_valid_idx]
                    else:
                        # No frontiers outside - choose furthest
                        furthest_idx = np.argmax(distances_to_robot)
                        target_frontier = frontiers_array[furthest_idx]
                        target_dist = distances_to_robot[furthest_idx]

                    # Find nearest graph node to target frontier (always navigate to existing nodes)
                    target = self._snap_to_nearest_node(target_frontier)
                    self.next_waypoint = target
                    self.next_waypoint_list = []
                    rospy.logwarn(f"[Warning] Breaking oscillation by moving to node near frontier (dist={target_dist:.1f}m)")

                    waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                    self.waypoint_pub.publish(waypoint_msg)
                    self.history_waypoint_list.append((self.next_waypoint[0], self.next_waypoint[1]))
                    return

        # Check for stuck condition (same waypoint selected repeatedly)
        # Also check if robot is not making progress toward waypoint
        if len(self.history_waypoint_list) > 4:
            # Round waypoints for comparison
            recent_waypoints = [(round(wp[0], 0), round(wp[1], 0)) for wp in self.history_waypoint_list[-4:]]
            unique_waypoints = set(recent_waypoints)

            # Check if selecting same waypoint repeatedly (even if not A-B-A-B)
            is_stuck = len(unique_waypoints) <= 1

            # Also check A-B pattern (alternating between 2 waypoints)
            if len(unique_waypoints) == 2 and len(recent_waypoints) >= 4:
                # Check if it's alternating A-B-A-B
                if recent_waypoints[0] == recent_waypoints[2] and recent_waypoints[1] == recent_waypoints[3]:
                    is_stuck = True

            if is_stuck:
                rospy.logwarn(f"[Warning] Robot appears stuck! Recent waypoints: {recent_waypoints}")
                # Force frontier-based navigation to break out of loop
                if hasattr(self, 'robot') and self.robot.frontier is not None and len(self.robot.frontier) > 0:
                    frontiers_array = np.array(list(self.robot.frontier)).reshape(-1, 2)
                    # Find frontier that is furthest from current position
                    distances = np.linalg.norm(frontiers_array - self.robot_location, axis=1)
                    # Get top 5 furthest frontiers and pick randomly to add exploration
                    top_indices = np.argsort(distances)[-5:]
                    chosen_idx = np.random.choice(top_indices)
                    target_frontier = frontiers_array[chosen_idx]

                    # Find nearest graph node to target frontier (always navigate to existing nodes)
                    target = self._snap_to_nearest_node(target_frontier)
                    self.next_waypoint = target
                    self.next_waypoint_list = []
                    rospy.logwarn(f"[Warning] Breaking stuck by moving to node near distant frontier")

                    waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                    self.waypoint_pub.publish(waypoint_msg)
                    # Clear history to prevent immediate re-detection
                    self.history_waypoint_list = []
                    self.history_waypoint_list.append((self.next_waypoint[0], self.next_waypoint[1]))
                    return

        # If planned one more step, use it
        if len(self.next_waypoint_list) > 0:
            if np.linalg.norm(self.next_waypoint - self.robot_location) > parameter.THR_TO_WAYPOINT:
                pass
            else:
                self.robot_location = self.next_waypoint
                self.next_waypoint = self.next_waypoint_list.pop(0)
                waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                self.waypoint_pub.publish(waypoint_msg)

        self.next_waypoint_list = []

        # ============================================================
        # ALWAYS update planning state (map, frontiers, graph)
        # This matches the original ARiADNE-ROS-Planner behavior:
        # map/frontier/graph are updated EVERY cycle, not just when
        # the waypoint is reached. Only inference is skipped.
        # ============================================================
        robot_node_location = self.robot_location
        self.robot.update_planning_state(self.map_info, robot_node_location)

        # Skip inference (not map update) if waypoint not yet reached
        if self.next_waypoint is not None:
            if np.linalg.norm(self.next_waypoint - self.robot_location) > parameter.THR_TO_WAYPOINT:
                # Track position to detect physical stuck
                if len(self.position_history) > 0:
                    last_pos = self.position_history[-1]
                    if np.linalg.norm(self.robot_location - last_pos) < 0.5:
                        self.stuck_count += 1
                    else:
                        self.stuck_count = 0
                self.position_history.append(self.robot_location.copy())
                if len(self.position_history) > 20:
                    self.position_history.pop(0)

                # If stuck for 3+ checks, robot can't reach waypoint physically
                if self.stuck_count >= 3:
                    rospy.logwarn(f"[StuckDetect] Robot stuck at {self.robot_location} for "
                                 f"{self.stuck_count} cycles! Forcing replan...")
                    self.stuck_count = 0
                    # Fall through to inference
                else:
                    # Robot still navigating - skip inference, keep current waypoint
                    return

        # Check termination status
        utility_sum = sum(self.robot.utility) if self.robot.utility is not None else 0
        n_frontiers = len(self.robot.frontier) if self.robot.frontier is not None else 0
        n_nodes = len(self.robot.node_coords) if self.robot.node_coords is not None else 0

        rospy.loginfo(f"[Debug] Step {self.step}: Nodes={n_nodes}, Frontiers={n_frontiers}, TotalUtility={utility_sum}")

        # Only complete if both utility is 0 AND no frontiers remain
        if self.robot.utility is None or (utility_sum == 0 and n_frontiers == 0):
            g = "\033[92m"
            n = "\033[0m"
            rospy.loginfo(f"{g}Enhanced RL Planner: Exploration Completed{n}")
            self.done = True
            run_time = Float32()
            run_time.data = 0
            self.run_time_pub.publish(run_time)
            return

        # If utility is 0 but frontiers exist, use frontier-based fallback
        if utility_sum == 0 and n_frontiers > 0:
            rospy.logwarn(f"[Warning] Utility=0 but {n_frontiers} frontiers exist! Using frontier fallback...")

            # Find nearest frontier as waypoint
            frontiers_array = np.array(list(self.robot.frontier)).reshape(-1, 2)
            distances = np.linalg.norm(frontiers_array - self.robot_location, axis=1)
            nearest_idx = np.argmin(distances)
            nearest_frontier = frontiers_array[nearest_idx]

            # Find nearest graph node to frontier (always navigate to existing nodes)
            target = self._snap_to_nearest_node(nearest_frontier)
            self.next_waypoint = target
            self.next_waypoint_list = []
            self.history_waypoint_list.append((self.next_waypoint[0], self.next_waypoint[1]))

            waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
            self.waypoint_pub.publish(waypoint_msg)

            run_time = Float32()
            run_time.data = time.time() - t1
            self.run_time_pub.publish(run_time)

            self.step += 1
            if self.publish_graph:
                self.visualize_graph()
            return

        # Get RL observation (6D features)
        t2 = time.time()
        observation = self.robot.get_observation(self.robot_location)
        t3 = time.time()

        # Network inference to get next waypoint
        next_location, next_node_index = self.robot.select_next_waypoint(observation)
        current_node_index = self.robot.current_index

        # ================================================================
        # ANTI-OSCILLATION: Reject recently selected nodes and blacklisted pairs
        #
        # This prevents the model from repeatedly selecting the same nodes.
        # The key insight: the loop escape mechanism (which sends robot to a
        # distant node) breaks the A-B-A-B pattern in history_waypoint_list,
        # preventing the coordinate-based oscillation detector from firing.
        # So we use NODE INDEX tracking instead, which is immune to this.
        # ================================================================
        rejected = False
        original_next = next_node_index

        # Check 1: Is this node in the oscillation blacklist?
        if self._is_oscillation_pair(current_node_index, next_node_index):
            rospy.logwarn(f"[AntiOsc] Rejecting blacklisted pair: "
                         f"{current_node_index} -> {next_node_index}")
            rejected = True

        # Check 2: Was this node recently selected? (prevents revisiting)
        if not rejected and self._is_node_recently_selected(next_node_index):
            rospy.logwarn(f"[AntiOsc] Rejecting recently selected node {next_node_index} "
                         f"(recent: {self.recent_node_selections})")
            rejected = True

        # Check 3: Anti-backtracking (original logic, kept as additional check)
        if not rejected and len(self.history_waypoint_list) >= 2:
            prev_prev = np.array(self.history_waypoint_list[-2])
            if np.linalg.norm(next_location - prev_prev) < parameter.THR_TO_WAYPOINT:
                rospy.logwarn(f"[AntiOsc] Rejecting backtrack to history[-2]")
                rejected = True

        if rejected:
            # Find the best alternative from connected neighbors
            alt = self._find_anti_oscillation_waypoint(next_node_index)
            if alt is not None:
                alt_location, alt_node = alt
                # Also check that the alternative isn't blacklisted or recently selected
                if (not self._is_oscillation_pair(current_node_index, alt_node) and
                        not self._is_node_recently_selected(alt_node)):
                    rospy.logwarn(f"[AntiOsc] Replaced node {next_node_index} -> "
                                f"node {alt_node} (best connected alternative)")
                    next_location, next_node_index = alt_location, alt_node
                else:
                    # Alternative is also bad, try distant high-utility node
                    rospy.logwarn(f"[AntiOsc] Alternative {alt_node} also rejected, "
                                f"trying distant escape...")
                    exclude = set(self.recent_node_selections) | {next_node_index}
                    alt2 = self._find_distant_high_utility_node(exclude)
                    if alt2 is not None:
                        alt2_loc, alt2_idx = alt2
                        rospy.logwarn(f"[AntiOsc] Escape to distant node {alt2_idx} "
                                     f"(dist={np.linalg.norm(alt2_loc - self.robot_location):.1f}m)")
                        next_location, next_node_index = alt2_loc, alt2_idx
                    else:
                        # No good alternative at all - accept original to avoid deadlock
                        rospy.logwarn(f"[AntiOsc] No alternatives found, accepting original "
                                     f"node {original_next}")
                        next_location = self.robot.node_coords[original_next].copy()
                        next_node_index = original_next
            else:
                # No connected alternative, try distant
                exclude = set(self.recent_node_selections) | {next_node_index}
                alt2 = self._find_distant_high_utility_node(exclude)
                if alt2 is not None:
                    alt2_loc, alt2_idx = alt2
                    rospy.logwarn(f"[AntiOsc] No connected alt, escape to distant node {alt2_idx}")
                    next_location, next_node_index = alt2_loc, alt2_idx

        # Record this selection
        self._add_to_recent_selections(next_node_index)

        # Debug: Log waypoint selection
        rospy.loginfo(f"[Debug] Selected waypoint: {next_location}, node_index: {next_node_index}, "
                      f"robot_location: {self.robot_location}")

        self.next_waypoint_list.append(next_location)
        if len(self.history_waypoint_list) > 0:
            if (next_location[0], next_location[1]) != self.history_waypoint_list[-1]:
                self.history_waypoint_list.append((next_location[0], next_location[1]))
        else:
            self.history_waypoint_list.append((next_location[0], next_location[1]))

        # ================================================================
        # MULTI-STEP PLANNING: Plan ahead when waypoint is too close or
        # has zero utility, so robot reaches a meaningful destination.
        # ================================================================
        waypoint_dist = np.linalg.norm(next_location - self.robot_location)
        should_plan_ahead = False

        if self.robot.utility is not None and next_node_index < len(self.robot.utility):
            if self.robot.utility[next_node_index] == 0:
                should_plan_ahead = True

        if waypoint_dist < parameter.THR_NEXT_WAYPOINT:
            should_plan_ahead = True

        if should_plan_ahead:
            current_node = next_node_index
            current_obs = observation
            max_planning_depth = 5
            planned_nodes = {next_node_index}  # Track visited to detect loops
            loop_detected = False

            for depth in range(max_planning_depth):
                next_obs = self.robot.get_next_observation(current_node, current_obs)
                further_location, further_node = self.robot.select_next_waypoint(next_obs)

                # Detect planning loop (A->B->A)
                if further_node in planned_nodes:
                    rospy.loginfo(f"[PlanAhead] Loop at depth {depth+1}: "
                                 f"node {further_node} already visited. Stop.")
                    loop_detected = True
                    # Blacklist the oscillation pair
                    self._add_oscillation_pair(current_node, further_node)
                    break

                planned_nodes.add(further_node)
                further_dist = np.linalg.norm(further_location - self.robot_location)

                if further_dist < parameter.NODE_RESOLUTION:
                    self.next_waypoint_list = []

                self.next_waypoint_list.append(further_location)

                if further_dist >= parameter.THR_NEXT_WAYPOINT:
                    break

                current_node = further_node
                current_obs = next_obs

            # If loop detected and all waypoints are too close, find a distant alternative
            if loop_detected:
                farthest_wp_dist = 0
                if self.next_waypoint_list:
                    farthest_wp_dist = max(
                        np.linalg.norm(np.array(wp) - self.robot_location)
                        for wp in self.next_waypoint_list
                    )
                if farthest_wp_dist < parameter.THR_NEXT_WAYPOINT:
                    exclude = planned_nodes | set(self.recent_node_selections)
                    alt = self._find_distant_high_utility_node(exclude)
                    if alt is not None:
                        alt_loc, alt_idx = alt
                        rospy.logwarn(f"[PlanAhead] Loop escape: replacing with "
                                     f"distant node {alt_idx} "
                                     f"(dist={np.linalg.norm(alt_loc - self.robot_location):.1f}m)")
                        self.next_waypoint_list = [alt_loc]
                        next_location = alt_loc
                        next_node_index = alt_idx

        t4 = time.time()

        # Get waypoint message
        self.next_waypoint = self.next_waypoint_list.pop(0)
        waypoint_msg = self.waypoint_wrapper(self.next_waypoint)

        # Get planning time message
        run_time = Float32()
        run_time.data = t4 - t1

        # Publish
        self.run_time_pub.publish(run_time)
        self.waypoint_pub.publish(waypoint_msg)

        self.step += 1
        if self.publish_graph:
            self.visualize_graph()
        if self.publish_spectral:
            self.visualize_spectral_features()

    def detect_waypoint_loop(self, max_length=6):
        """Detect if waypoints are in a loop."""
        if len(self.history_waypoint_list) < max_length:
            return False

        waypoint_list_to_check = self.history_waypoint_list[-max_length:]
        loop = []
        for i, waypoint in enumerate(waypoint_list_to_check[:-1]):
            if waypoint == waypoint_list_to_check[-1]:
                loop = waypoint_list_to_check[i:]

        if loop:
            loop_length = len(loop)
            if len(self.history_waypoint_list) < 2 * loop_length + 1:
                return False
            waypoint_list_to_check2 = self.history_waypoint_list[-max_length - loop_length + 1:-loop_length + 1]
            loop2 = []
            for i, waypoint in enumerate(waypoint_list_to_check2[:-1]):
                if waypoint == waypoint_list_to_check2[-1]:
                    loop2 = waypoint_list_to_check2[i:]
                    break
            if loop2:
                return True
            else:
                return False
        return False

    def visualize_graph(self):
        """Visualize graph edges and nodes."""
        if self.robot.node_coords is None or self.robot.graph_edges is None:
            return

        # Visualize edges
        edges = Marker()
        edges.header.frame_id = 'map'
        edges.header.stamp = rospy.Time.now()
        edges.type = Marker.LINE_LIST
        edges.scale.x = 0.1
        edges.color.r = 0.0
        edges.color.g = 0.6
        edges.color.b = 0.0
        edges.color.a = 1.0
        edges.pose.orientation.x = 0.0
        edges.pose.orientation.y = 0.0
        edges.pose.orientation.z = 0.0
        edges.pose.orientation.w = 1.0

        for from_node_str, neighbors in self.robot.graph_edges.items():
            try:
                from_node = int(from_node_str)
                if from_node < len(self.robot.node_coords):
                    # node_coords is already in WORLD coordinates (meters)
                    start_world = self.robot.node_coords[from_node]

                    for to_node_str in neighbors.keys():
                        to_node = int(to_node_str)
                        if to_node < len(self.robot.node_coords):
                            end_world = self.robot.node_coords[to_node]

                            start = Point()
                            start.x = start_world[0]
                            start.y = start_world[1]

                            end = Point()
                            end.x = (start_world[0] + end_world[0]) / 2
                            end.y = (start_world[1] + end_world[1]) / 2

                            edges.points.append(start)
                            edges.points.append(end)
            except (ValueError, TypeError):
                continue

        self.edge_pub.publish(edges)

        # Visualize nodes
        nodes = []
        for i, node_coords in enumerate(self.robot.node_coords):
            # node_coords is already in WORLD coordinates (meters), no conversion needed
            utility = self.robot.utility[i] if self.robot.utility is not None and i < len(self.robot.utility) else 0
            nodes.append((node_coords[0], node_coords[1], 0.0, float(utility)))

        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "map"
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1)
        ]
        nodes_pc = point_cloud2.create_cloud(header, fields, nodes)
        self.node_pub.publish(nodes_pc)

        # Visualize frontiers
        frontiers = []
        for frontier in self.robot.frontier:
            frontiers.append((frontier[0], frontier[1], 0))
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "map"
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        frontiers_pc = point_cloud2.create_cloud(header, fields, frontiers)
        self.frontier_pub.publish(frontiers_pc)

    def visualize_spectral_features(self):
        """
        Visualize spectral features (bridge points and clusters).

        Creates rich visualizations similar to spectral_visualizer.py:
        - Bridge points: Red spheres
        - Cluster nodes: Colored spheres based on cluster ID
        - Cluster labels: PointCloud2 with intensity encoding
        """
        if self.robot.node_coords is None:
            return

        # ========== Visualize Bridge Points (Red Spheres) ==========
        if self.robot.bridge_labels is not None:
            bridge_marker = Marker()
            bridge_marker.header.frame_id = 'map'
            bridge_marker.header.stamp = rospy.Time.now()
            bridge_marker.ns = "bridge_points"
            bridge_marker.id = 0
            bridge_marker.type = Marker.SPHERE_LIST
            bridge_marker.action = Marker.ADD
            bridge_marker.scale.x = 0.4  # Sphere diameter
            bridge_marker.scale.y = 0.4
            bridge_marker.scale.z = 0.4
            bridge_marker.pose.orientation.w = 1.0

            # Red color for bridge points
            from std_msgs.msg import ColorRGBA
            for i, node_coords in enumerate(self.robot.node_coords):
                if i < len(self.robot.bridge_labels) and self.robot.bridge_labels[i] > 0:
                    # node_coords is already in WORLD coordinates (meters)
                    point = Point()
                    point.x = node_coords[0]
                    point.y = node_coords[1]
                    point.z = 0.5  # Elevate to show clearly
                    bridge_marker.points.append(point)

                    # Bright red color for bridge points
                    color = ColorRGBA()
                    color.r = 1.0
                    color.g = 0.0
                    color.b = 0.0
                    color.a = 0.9
                    bridge_marker.colors.append(color)

            if len(bridge_marker.points) > 0:
                self.bridge_pub.publish(bridge_marker)
                rospy.loginfo(f"[Spectral Viz] Published {len(bridge_marker.points)} bridge points")

        # ========== Visualize Cluster Labels (Colored Spheres) ==========
        if self.robot.cluster_labels is not None:
            cluster_marker = Marker()
            cluster_marker.header.frame_id = 'map'
            cluster_marker.header.stamp = rospy.Time.now()
            cluster_marker.ns = "cluster_nodes"
            cluster_marker.id = 0
            cluster_marker.type = Marker.SPHERE_LIST
            cluster_marker.action = Marker.ADD
            cluster_marker.scale.x = 0.3  # Slightly smaller than bridge points
            cluster_marker.scale.y = 0.3
            cluster_marker.scale.z = 0.3
            cluster_marker.pose.orientation.w = 1.0

            # Generate color palette for clusters
            n_clusters = int(max(self.robot.cluster_labels)) + 1 if len(self.robot.cluster_labels) > 0 else 1
            colors = self._generate_cluster_colors(n_clusters)

            from std_msgs.msg import ColorRGBA
            for i, node_coords in enumerate(self.robot.node_coords):
                if i < len(self.robot.cluster_labels):
                    # node_coords is already in WORLD coordinates (meters)
                    point = Point()
                    point.x = node_coords[0]
                    point.y = node_coords[1]
                    point.z = 0.2  # Slightly elevated
                    cluster_marker.points.append(point)

                    # Color based on cluster ID
                    cluster_id = int(self.robot.cluster_labels[i])
                    rgb = colors[cluster_id % len(colors)]
                    color = ColorRGBA()
                    color.r = rgb[0]
                    color.g = rgb[1]
                    color.b = rgb[2]
                    color.a = 0.7
                    cluster_marker.colors.append(color)

            if len(cluster_marker.points) > 0:
                self.cluster_pub.publish(cluster_marker)
                rospy.loginfo(f"[Spectral Viz] Published {len(cluster_marker.points)} nodes in {n_clusters} clusters")

            # ========== Also publish as PointCloud2 for compatibility ==========
            cluster_points = []
            for i, node_coords in enumerate(self.robot.node_coords):
                if i < len(self.robot.cluster_labels):
                    # node_coords is already in WORLD coordinates (meters)
                    cluster_id = self.robot.cluster_labels[i]
                    cluster_points.append((node_coords[0], node_coords[1], 0.0, float(cluster_id)))

            if cluster_points:
                header = Header()
                header.stamp = rospy.Time.now()
                header.frame_id = "map"
                fields = [
                    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                    PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1)
                ]
                cluster_pc = point_cloud2.create_cloud(header, fields, cluster_points)
                self.cluster_cloud_pub.publish(cluster_pc)

    def _generate_cluster_colors(self, n_clusters):
        """
        Generate distinct colors for cluster visualization.

        Uses HSV color space to create visually distinct colors,
        similar to spectral_visualizer.py approach.

        Args:
            n_clusters: Number of clusters

        Returns:
            List of (r, g, b) tuples in [0, 1] range
        """
        import colorsys
        colors = []
        for i in range(n_clusters):
            # Distribute hues evenly around color wheel
            hue = i / float(n_clusters)
            saturation = 0.8  # High saturation for vibrant colors
            value = 0.9  # High brightness
            rgb = colorsys.hsv_to_rgb(hue, saturation, value)
            colors.append(rgb)
        return colors


def get_coords_from_cell_position(cell_position, map_info):
    """Convert pixel position to world coordinates."""
    x = map_info.map_origin_x + cell_position[0] * map_info.cell_size
    y = map_info.map_origin_y + cell_position[1] * map_info.cell_size
    return np.array([x, y])


if __name__ == '__main__':
    rospy.init_node('enhanced_rl_planner', anonymous=True)
    enhanced_runner = EnhancedRunner()
