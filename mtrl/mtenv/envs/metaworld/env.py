# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import random
from typing import Any, Callable, Dict, List, Optional, Tuple
from mtrl.utils.types import ConfigType
from mtrl.mtenv.envs.wrappers import SeedWrapper, ScaleRewardWrapper, MaxStepWrapper

import metaworld
from gym import Env

EnvBuilderType = Callable[[], Env]
TaskStateType = int
TaskObsType = int
EnvIdToTaskMapType = Dict[str, metaworld.Task]


def get_list_of_func_to_make_envs(
    config: ConfigType,
    benchmark: Optional[metaworld.Benchmark],
    benchmark_name: str,
    env_id_to_task_map: Optional[EnvIdToTaskMapType],
    random_goal: bool = False,
    task_name: str = "pick-place-v2",
    num_copies_per_env: int = 1,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Return a list of functions to construct the MetaWorld environments
    and a mapping of environment ids to tasks.

    Args:
        benchmark (Optional[metaworld.Benchmark]): `benchmark` to create
            tasks from.
        benchmark_name (str): name of the `benchmark`. This is used only
            when the `benchmark` is None.
        env_id_to_task_map (Optional[EnvIdToTaskMapType]): In MetaWorld,
            each environment can be associated with multiple tasks. This
            dict persists the mapping between environment ids and tasks.
        task_name (str, optional): In case of MT1, only . Defaults to
            "pick-place-v2".
        num_copies_per_env (int, optional): Number of copies to create for
            each environment. Defaults to 1.

    Raises:
        ValueError: if `benchmark` is None and `benchmark_name` is not
            MT1, MT10, or MT50.

    Returns:
        Tuple[List[Any], Dict[str, Any]]: A tuple of two elements. The
        first element is a list of functions to construct the MetaWorld
        environments and the second is a mapping of environment ids (which are the same as environment names in MetaWorld)
        to tasks.

    """
    if not benchmark:
        if benchmark_name == "MT1":
            benchmark = metaworld.ML1(task_name)
        elif benchmark_name == "MT10":
            benchmark = metaworld.MT10()
        elif benchmark_name == "MT50":
            benchmark = metaworld.MT50()
        else:
            raise ValueError(f"benchmark_name={benchmark_name} is not valid.")

    env_id_list = list(benchmark.train_classes.keys())

    def _get_class_items(current_benchmark):
        """
            return:  name: env_cls
                odict_items([
                    ("reach-v2", SawyerReachEnvV2),
                    ("push-v2", SawyerPushEnvV2),
                    ("pick-place-v2", SawyerPickPlaceEnvV2),
                    ("door-open-v2", SawyerDoorEnvV2),
                    ...
                ])
        """
        return current_benchmark.train_classes.items()

    def _get_tasks(current_benchmark):
        """
            return:
                [
                    Task(env_name="reach-v2", data=b"..."),
                    Task(env_name="reach-v2", data=b"..."),
                    ...
                    Task(env_name="push-v2", data=b"..."),
                    ...
                ]
                其中 data 是 pickle.dumps(task_data)，task_data 包含了 task 的所有信息，例如 goal、reward 等等。对于 MT10 和 MT50 来说，每个 env_name 都会对应多个 task，因为它们是 multi-task 的 benchmark。
                data = {
                    "rand_vec": np.array([...]),          # goal / object init 等随机参数
                    "env_cls": SawyerReachEnvV2,          # 对应环境类
                    "partially_observable": False
                }
        """
        return current_benchmark.train_tasks

    def _get_env_id_to_task_map() -> EnvIdToTaskMapType:
        """
            从当前benchmark中为每个环境从对应任务池中随机选择一个 task，构建 env_id_to_task_map。
        """
        env_id_to_task_map: EnvIdToTaskMapType = {}
        current_benchmark = benchmark
        for env_id in env_id_list: # env_id 就是 env_name，例如 "reach-v2"
            for name, _ in _get_class_items(current_benchmark):
                if name == env_id:
                    task = random.choice(
                        [
                            task
                            for task in _get_tasks(current_benchmark)
                            if task.env_name == name
                        ]
                    )
                    env_id_to_task_map[env_id] = task
        return env_id_to_task_map

    if env_id_to_task_map is None:
        env_id_to_task_map: EnvIdToTaskMapType = _get_env_id_to_task_map()  # type: ignore[no-redef]
    assert env_id_to_task_map is not None

    def get_func_to_make_envs(env_id: str):
        """
            装饰器，用来返回创建指定env_id环境的函数_make_env
        """
        current_benchmark = benchmark

        def _make_env():
            for name, env_cls in _get_class_items(current_benchmark):
                if name == env_id:
                    env = env_cls()
                    task = env_id_to_task_map[env_id]
                    env.set_task(task)
                    env._freeze_rand_vec = not random_goal
                    env = SeedWrapper(env)
                    if 'wrappers' in config.env:
                        if 'scale_reward_wrapper' in config.env.wrappers:
                            env = ScaleRewardWrapper(env, reward_scale=config.env.wrappers.scale_reward_wrapper.reward_scale)
                        if 'max_step_wrapper' in config.env.wrappers:
                            env = MaxStepWrapper(env, max_step=config.env.wrappers.max_step_wrapper.max_step)
                    return env

        return _make_env

    if num_copies_per_env > 1:
        env_id_list = [
            [env_id for _ in range(num_copies_per_env)] for env_id in env_id_list
        ]
        # 二维列表展平为一维列表
        env_id_list = [
            env_id for env_id_sublist in env_id_list for env_id in env_id_sublist
        ]

    funcs_to_make_envs = [get_func_to_make_envs(env_id) for env_id in env_id_list] # 函数列表，每个元素是创建对应 env_id 环境的函数

    return funcs_to_make_envs, env_id_to_task_map

