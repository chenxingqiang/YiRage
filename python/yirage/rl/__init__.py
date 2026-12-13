# Copyright 2025 Chen Xingqiang (YiRage Project)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
YiRage RL-Guided Kernel Search Module

Complete closed-loop integration:

    ┌─────────────────────────────────────────────────────────────┐
    │                     Closed Loop                              │
    │                                                              │
    │  RL Policy ──action──> YiRage Env ──verify(GPU)──> reward   │
    │      │                      │                        │       │
    │      └──────── obs <────────┴───── feedback <────────┘       │
    │                                                              │
    │                    policy update                             │
    └─────────────────────────────────────────────────────────────┘

Key Components:
- YiRageSearchEnv: Gymnasium environment bridging RL and YiRage
- GPUVerifier: Ray Actor for GPU-based fingerprint verification
- VerifierPool: Manages GPU resources for async verification
- RewardComputer: Multi-objective reward computation
"""

from importlib import import_module

# Hardware inspection and offline search must not load the optional training
# environment or RLlib. Resolve public imports only when explicitly requested.
_EXPORTS = {
    # env
    "YiRageSearchEnv": ".env",
    "EnvConfig": ".env",
    "ActionSpace": ".env",
    "ObservationSpace": ".env",
    # verifier
    "GPUVerifier": ".verifier",
    "VerifierPool": ".verifier",
    "VerifyResult": ".verifier",
    "ProfileResult": ".verifier",
    "AccelForgeVerifier": ".verifier",
    # training
    "train_rl_search": ".training",
    "TrainingConfig": ".training",
    "YiRageCallbacks": ".training",
    "GRPOConfig": ".training",
    "GRPOTrainer": ".training",
    # hardware
    "HardwareProfile": ".hardware",
    "WorkloadSpec": ".hardware",
    "PerformanceEstimate": ".hardware",
    "HardwareRegistry": ".hardware",
    "detect_hardware": ".hardware",
    "get_hardware_features": ".hardware",
    "ConfigGenerator": ".hardware",
    "HardwareSearchCoupling": ".hardware",
    "get_optimal_config": ".hardware",
    "AccelForgeBridge": ".hardware",
    "AccelForgeDesignPoint": ".hardware",
    "AccelForgeMetrics": ".hardware",
    "AccelForgeDetector": ".hardware",
    "get_accelforge_availability": ".hardware",
    "is_accelforge_available": ".hardware",
    "SurrogateModel": ".hardware",
    "CalibrationPoint": ".hardware",
    # features
    "MuGraphFeature": ".features",
    "OperatorFeature": ".features",
    "TensorFeature": ".features",
    "FeatureProcessor": ".features",
    "FeatureNormalizer": ".features",
    "GraphFeatureExtractor": ".features",
    "DynamicFeatureDict": ".features",
    "DynamicFeatureProcessor": ".features",
    "FeatureSpec": ".features",
    "FEATURE_REGISTRY": ".features",
    # models
    "GraphEncoder": ".models",
    "SimpleGraphEncoder": ".models",
    # search
    "AcceleratorEnv": ".search",
    "AcceleratorActionSpace": ".search",
    "AcceleratorObservationSpace": ".search",
    "AcceleratorDesignConstraints": ".search",
    "ParetoFrontTracker": ".search",
    "ParetoPoint": ".search",
    "KernelCharacteristics": ".search",
    "HardwareConfig": ".search",
    "SearchSpaceConstraints": ".search",
    "ConfigActionSpace": ".search",
    "ConfigObservationSpace": ".search",
    "ConstrainedGraphActionSpace": ".search",
    "GraphObservationSpace": ".search",
    "GraphAction": ".search",
    "HierarchicalSearchEnv": ".search",
    "ConfigEnv": ".search",
    "ConstrainedGraphEnv": ".search",
    "HierarchicalTrainer": ".search",
    "HierarchicalSearchCoordinator": ".search",
    "BatchSearchAPI": ".search",
    "BatchSearchConfig": ".search",
    "KernelSearchResult": ".search",
    "KernelMigrationEngine": ".search",
    "MigrationResult": ".search",
    "BackendCapability": ".search",
    "BACKEND_CAPABILITIES": ".search",
    "PersistentKernelConfig": ".search",
    "PersistentKernelSearchSpace": ".search",
    # cluster
    "ClusterTopology": ".cluster",
    "ComputeNode": ".cluster",
    "DeviceSpec": ".cluster",
    "DeviceType": ".cluster",
    "NetworkLink": ".cluster",
    "TopologyType": ".cluster",
    "ComputeTask": ".cluster",
    "TensorSpec": ".cluster",
    "TaskGraph": ".cluster",
    "SubTask": ".cluster",
    "Operator": ".cluster",
    "OperatorType": ".cluster",
    "DataType": ".cluster",
    "ClusterSimulator": ".cluster",
    "SimulatedExecution": ".cluster",
    "CommunicationModel": ".cluster",
    "UniversalOptimizer": ".cluster",
    "OptimizationConfig": ".cluster",
    "OptimizationStrategy": ".cluster",
    "OptimizationResult": ".cluster",
    "E2EOptimizer": ".cluster",
    "OptimizationRequest": ".cluster",
    "OptimizationOutput": ".cluster",
    "optimize_any_task": ".cluster",
    "SimulatedExecutor": ".cluster",
    "ExecutionPlan": ".cluster",
    "ExecutionResult": ".cluster",
    "RayClusterOptimizer": ".cluster",
    "RayClusterConfig": ".cluster",
    "DistributedSearchResult": ".cluster",
    "create_ray_optimizer": ".cluster",
    "is_ray_available": ".cluster",
    "ActionMaskingModel": ".models",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module(module, __name__), name)
    except ImportError:
        if name != "ActionMaskingModel":
            raise
        value = None
    globals()[name] = value
    return value


__all__ = [
    # Hardware Detection
    "HardwareProfile",
    "WorkloadSpec",
    "PerformanceEstimate",
    "HardwareRegistry",
    "detect_hardware",
    "get_hardware_features",
    "ConfigGenerator",
    "HardwareSearchCoupling",
    "get_optimal_config",
    # AccelForge Integration
    "AccelForgeBridge",
    "AccelForgeDesignPoint",
    "AccelForgeMetrics",
    "AccelForgeDetector",
    "get_accelforge_availability",
    "is_accelforge_available",
    # Surrogate Model (Problem 5)
    "SurrogateModel",
    "CalibrationPoint",
    # Feature Extraction
    "MuGraphFeature",
    "OperatorFeature",
    "TensorFeature",
    "FeatureProcessor",
    "FeatureNormalizer",
    "GraphFeatureExtractor",
    # Dynamic Features (Problem 4)
    "DynamicFeatureDict",
    "DynamicFeatureProcessor",
    "FeatureSpec",
    "FEATURE_REGISTRY",
    # Neural Network Models
    "GraphEncoder",
    "SimpleGraphEncoder",
    "ActionMaskingModel",
    # Environment (Flat)
    "YiRageSearchEnv",
    "EnvConfig",
    "ActionSpace",
    "ObservationSpace",
    # Verifier
    "GPUVerifier",
    "VerifierPool",
    "VerifyResult",
    "ProfileResult",
    "AccelForgeVerifier",
    # Training (Flat)
    "train_rl_search",
    "TrainingConfig",
    "YiRageCallbacks",
    # GRPO Training
    "GRPOConfig",
    "GRPOTrainer",
    # Hierarchical Search - Level 0 (Accelerator Design)
    "AcceleratorEnv",
    "AcceleratorActionSpace",
    "AcceleratorObservationSpace",
    "AcceleratorDesignConstraints",
    "ParetoFrontTracker",
    "ParetoPoint",
    # Bottom-up Feedback (Problem 1)
    "KernelCharacteristics",
    # Hierarchical Search - Level 1 (Config)
    "HardwareConfig",
    "SearchSpaceConstraints",
    "ConfigActionSpace",
    "ConfigObservationSpace",
    # Hierarchical Search - Level 2 (Graph)
    "ConstrainedGraphActionSpace",
    "GraphObservationSpace",
    "GraphAction",
    # Hierarchical Environments
    "HierarchicalSearchEnv",
    "ConfigEnv",
    "ConstrainedGraphEnv",
    # Hierarchical Training
    "HierarchicalTrainer",
    "HierarchicalSearchCoordinator",
    # Batch Search (Problem 3)
    "BatchSearchAPI",
    "BatchSearchConfig",
    "KernelSearchResult",
    # Cross-Backend Migration (Problem 6c)
    "KernelMigrationEngine",
    "MigrationResult",
    "BackendCapability",
    "BACKEND_CAPABILITIES",
    # Persistent Kernel (Problem 6d)
    "PersistentKernelConfig",
    "PersistentKernelSearchSpace",
    # Cluster Simulation
    "ClusterTopology",
    "ComputeNode",
    "DeviceSpec",
    "DeviceType",
    "NetworkLink",
    "TopologyType",
    # Task Representation
    "ComputeTask",
    "TensorSpec",
    "TaskGraph",
    "SubTask",
    "Operator",
    "OperatorType",
    "DataType",
    # Simulator
    "ClusterSimulator",
    "SimulatedExecution",
    "CommunicationModel",
    # Auto Optimizer
    "UniversalOptimizer",
    "OptimizationConfig",
    "OptimizationStrategy",
    "OptimizationResult",
    # E2E Optimizer
    "E2EOptimizer",
    "OptimizationRequest",
    "OptimizationOutput",
    "optimize_any_task",
    # Executor
    "SimulatedExecutor",
    "ExecutionPlan",
    "ExecutionResult",
    # Ray Optimizer
    "RayClusterOptimizer",
    "RayClusterConfig",
    "DistributedSearchResult",
    "create_ray_optimizer",
    "is_ray_available",
]


def is_available() -> bool:
    """Check if RL training is available (requires ray and rllib)."""
    try:
        import ray
        from ray import rllib

        return True
    except ImportError:
        return False

